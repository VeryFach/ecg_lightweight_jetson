"""Host regression checks that do not require private ECG records or a Jetson."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmark.metrics import summarize_latency_ms
from benchmark.verify import resolve_member
from deployment import MIXED_COUNTS, verify_engine, verify_mixed_policy
from infer import CLASSES, MODELS, HERE, model_path, normalized_input


class PublicRegressionTests(unittest.TestCase):
    def test_label_and_model_matrix(self):
        self.assertEqual(CLASSES, ("SR", "ST", "SB", "SVTA", "AFIB", "AFL"))
        self.assertEqual(len(MODELS), 6)
        self.assertEqual(MIXED_COUNTS, {"dscnn_kd": (6, 7), "mobilenetv2_kd": (11, 29),
                                        "shufflenetv2_kd": (14, 27)})
        for model in MODELS:
            self.assertTrue(model_path(model, "fp32").is_file())
            self.assertTrue(model_path(model, "int8_qdq").is_file())

    def test_normalization_exactly_once(self):
        stats = json.loads((HERE / "normalization_stats.json").read_text(encoding="utf-8"))
        mean = np.array(stats["mean"], dtype=np.float32).reshape(12, 1, 1)
        std = np.array(stats["std"], dtype=np.float32).reshape(12, 1, 1)
        fused = np.broadcast_to(mean + std, (12, 64, 64)).copy()
        normalized = normalized_input(fused)
        self.assertEqual(normalized.shape, (1, 12, 64, 64))
        self.assertEqual(normalized.dtype, np.float32)
        self.assertTrue(normalized.flags.c_contiguous)
        np.testing.assert_allclose(normalized, 1, atol=1e-5)
        self.assertFalse(np.allclose(normalized_input(normalized[0]), normalized))
        with self.assertRaises(ValueError): normalized_input(np.zeros((1, 12, 64, 64), np.float32))
        bad = fused.copy(); bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError): normalized_input(bad)

    def test_benchmark_summary_and_manifest_path(self):
        summary = summarize_latency_ms([1.0, 2.0, 3.0])
        self.assertEqual(summary["mean"], 2.0)
        self.assertEqual(summary["throughput_inferences_per_second"], 500.0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(resolve_member(root, "result.json"), root / "result.json")
            with self.assertRaises(ValueError): resolve_member(root, "../private.json")

    def test_engine_inspection_rejects_fp32_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            engine = root / "test.plan"; engine.write_bytes(b"engine")
            source = root / "model.onnx"; source.write_bytes(b"source")
            from deployment import sha256
            evidence = {"schema": "ecg_engine_inspection_v1", "engine_sha256": sha256(engine),
                        "source_onnx_sha256": sha256(source), "model": "dscnn_natural",
                        "requested_precision": "fp16",
                        "convolution_counts": {"FP16": 12, "INT8": 0, "FP32": 1, "UNKNOWN": 0}}
            engine.with_suffix(".plan.inspection.json").write_text(json.dumps(evidence), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "nonconforming"):
                verify_engine(engine, "dscnn_natural", "fp16", source)

    def test_frozen_stft_shape_and_finite_values(self):
        from frozen.preprocessing import representation_maps
        rate = 500
        time_axis = np.arange(5000) / rate
        signal = np.stack([np.sin(2 * np.pi * (1 + lead / 10) * time_axis)
                           for lead in range(12)], axis=1)
        fused, maps = representation_maps(signal, rate)
        self.assertEqual(fused.shape, (12, 64, 64))
        self.assertEqual(fused.dtype, np.float32)
        self.assertTrue(np.isfinite(fused).all())
        self.assertEqual(set(maps), {"short", "base", "long"})
        np.testing.assert_allclose(fused, (maps["short"] + maps["base"] + maps["long"]) / 3)

    def test_all_onnx_models_accept_frozen_input(self):
        import onnxruntime as ort
        x = normalized_input(np.zeros((12, 64, 64), np.float32))
        for model in MODELS:
            for precision in ("fp32", "int8_qdq"):
                with self.subTest(model=model, precision=precision):
                    session = ort.InferenceSession(str(model_path(model, precision)),
                                                   providers=["CPUExecutionProvider"])
                    inp = session.get_inputs()[0]
                    self.assertEqual(inp.type, "tensor(float)")
                    self.assertEqual(inp.shape, [1, 12, 64, 64])
                    out = np.asarray(session.run(None, {inp.name: x})[0])
                    self.assertEqual(out.shape, (1, 6))
                    self.assertTrue(np.isfinite(out).all())

    def test_benchmark_verifier_rejects_inconsistent_summary(self):
        from benchmark.verify import verify
        from deployment import sha256
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = [1.0] * 20
            summary = summarize_latency_ms(sample)
            summary["mean"] = 2.0
            result = {"schema": "ecg_physical_benchmark_v1", "device_tree_model": "NVIDIA Jetson Orin Nano",
                      "engine_sha256": "a" * 64, "source_onnx_sha256": "b" * 64,
                      "input_tensor_sha256": "c" * 64,
                      "model_only_cuda_event_ms": summary,
                      "model_only_cuda_event_samples_ms": sample,
                      "transfer_inclusive_wall_ms": summarize_latency_ms(sample),
                      "transfer_inclusive_wall_samples_ms": sample}
            path = root / "benchmark.json"
            path.write_text(json.dumps(result), encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"schema": "ecg_benchmark_artifacts_v1", "result": "benchmark.json",
                                            "files": [{"path": "benchmark.json", "size_bytes": path.stat().st_size,
                                                       "sha256": sha256(path)}]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differs from raw samples"):
                verify(manifest)

    def test_cohort_onnx_evaluation_uses_one_normalization(self):
        from evaluation.cohort_schema import preprocessing_bundle_version, sha256_file
        from evaluation.evaluate import evaluate
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tensor = root / "sample.npy"
            np.save(tensor, np.zeros((12, 64, 64), dtype=np.float32))
            manifest = root / "cohort.json"
            row = {"record_uid": "synthetic", "source_dataset": "PTBXL", "fold": "1",
                   "label_index": 0, "label_name": "SR", "input_tensor_reference": "sample.npy",
                   "input_sha256": sha256_file(tensor),
                   "preprocessing_version": preprocessing_bundle_version(HERE),
                   "normalization_hash": sha256_file(HERE / "normalization_stats.json"),
                   "split_provenance": "synthetic test only"}
            manifest.write_text(json.dumps({"schema": "stage_04c_cohort_manifest_v1", "records": [row]}),
                                encoding="utf-8")
            result = evaluate(manifest, "dscnn_natural", "onnx", "fp32")
            self.assertEqual(result["samples"], 1)
            self.assertTrue(result["normalization_applied_once"])
            self.assertEqual(result["class_order"], list(CLASSES))

    def test_mixed_policy_requires_explicit_selected_precision(self):
        names = json.loads((HERE / "docs/mixed_policy_nodes.json").read_text(encoding="utf-8"))["dscnn_kd"]
        layers = [{"Name": name, "LayerType": "Convolution", "Precision": "FP16"} for name in names]
        verify_mixed_policy("dscnn_kd", layers)
        layers[0]["Precision"] = "FP32"
        with self.assertRaisesRegex(ValueError, "not explicitly inspected as FP16"):
            verify_mixed_policy("dscnn_kd", layers)


if __name__ == "__main__": unittest.main()
