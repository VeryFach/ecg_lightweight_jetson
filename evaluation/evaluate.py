"""Evaluate one user supplied fold manifest against ONNX or a verified TensorRT plan.

Manifest tensors are the frozen, *unnormalized* fused STFT representation.
No patient records or per UID predictions are written by this command.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluation.cohort_schema import (CLASSES, load_cohort_manifest,
    load_validated_tensor, preprocessing_bundle_version, resolve_tensor_path, sha256_file)
from infer import HERE, MODELS, model_path, normalized_input


def evaluate(manifest: Path, model: str, backend: str, precision: str,
             engine: Path | None = None, cohort_root: Path | None = None) -> dict:
    if model not in MODELS:
        raise ValueError("Unknown model")
    rows = load_cohort_manifest(manifest)
    expected_norm = sha256_file(HERE / "normalization_stats.json")
    expected_preprocess = preprocessing_bundle_version(HERE)
    for row in rows:
        if row["normalization_hash"] != expected_norm or row["preprocessing_version"] != expected_preprocess:
            raise ValueError("Manifest preprocessing or normalization provenance differs from this release")
    source = model_path(model, precision)
    if not source.is_file():
        raise FileNotFoundError(source)
    if backend == "onnx":
        if precision == "fp16":
            raise ValueError("The FP16 engine uses an FP32 source ONNX; select --precision fp32 for ONNX reference")
        import onnxruntime as ort
        session = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
        inputs = session.get_inputs()
        if len(inputs) != 1 or inputs[0].type != "tensor(float)" or list(inputs[0].shape) != [1, 12, 64, 64]:
            raise RuntimeError("ONNX input contract differs from float32 NCHW [1,12,64,64]")
        infer = lambda x: np.asarray(session.run(None, {inputs[0].name: x})[0])
        actual = "ONNX Runtime CPU; source graph " + precision
    elif backend == "tensorrt":
        if engine is None:
            raise ValueError("--engine is required for TensorRT")
        from deployment import verify_engine
        actual = verify_engine(engine, model, precision, source)
        from tensorrt_runner import TensorRTEngineRunner
        runner = TensorRTEngineRunner(engine)
        infer = lambda x: np.asarray(runner.run(x)[0]).reshape(1, 6)
    else:
        raise ValueError("Unknown backend")
    counts = np.zeros((6, 6), dtype=np.int64)
    for row in rows:
        tensor = load_validated_tensor(resolve_tensor_path(row, manifest, cohort_root), row["input_sha256"])
        x = normalized_input(tensor)
        logits = infer(x)
        if logits.shape != (1, 6) or not np.isfinite(logits).all():
            raise RuntimeError("Expected finite [1,6] logits")
        counts[row["label_index"], int(logits.argmax())] += 1
    support = counts.sum(axis=1)
    tp = np.diag(counts)
    predicted = counts.sum(axis=0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(6), where=(support + predicted) > 0)
    return {"schema": "ecg_cohort_summary_v1", "model": model, "backend": backend,
            "requested_precision": precision, "actual_precision_evidence": actual,
            "source_onnx_sha256": sha256_file(source), "cohort_manifest_sha256": sha256_file(manifest),
            "normalization_sha256": expected_norm, "normalization_applied_once": True,
            "class_order": list(CLASSES), "samples": len(rows), "accuracy": float(tp.sum() / len(rows)),
            "macro_f1": float(f1.mean()), "per_class_f1": f1.tolist(), "confusion_matrix": counts.tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cohort-root", type=Path)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--backend", choices=("onnx", "tensorrt"), required=True)
    parser.add_argument("--precision", choices=("fp32", "fp16", "int8_qdq", "mixed_qdq"), required=True)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--output", type=Path, help="Optional summary JSON; never contains UID data")
    args = parser.parse_args()
    result = evaluate(args.manifest, args.model, args.backend, args.precision, args.engine, args.cohort_root)
    payload = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
