"""Compare ONNX and verified TensorRT logits on training-fold-only tensors."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from deployment import verify_engine
from evaluation.cohort_schema import (load_cohort_manifest, load_validated_tensor,
    preprocessing_bundle_version, resolve_tensor_path, sha256_file)
from infer import HERE, MODELS, model_path, normalized_input


def parity(manifest: Path, model: str, precision: str, engine: Path,
           cohort_root: Path | None = None) -> dict:
    rows = load_cohort_manifest(manifest)
    if any(str(row["fold"]) not in {str(n) for n in range(3, 11)} for row in rows):
        raise ValueError("Training parity accepts only folds 3–10")
    expected_preprocess = preprocessing_bundle_version(HERE)
    expected_norm = sha256_file(HERE / "normalization_stats.json")
    if any(row["preprocessing_version"] != expected_preprocess or
           row["normalization_hash"] != expected_norm for row in rows):
        raise ValueError("Fixture preprocessing/normalization provenance mismatch")
    source = model_path(model, "fp32")
    actual = verify_engine(engine, model, precision, model_path(model, precision))
    import onnxruntime as ort
    from tensorrt_runner import TensorRTEngineRunner
    session = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    runner = TensorRTEngineRunner(engine)
    name = session.get_inputs()[0].name
    references, observed = [], []
    for row in rows:
        x = normalized_input(load_validated_tensor(resolve_tensor_path(row, manifest, cohort_root),
                                                  row["input_sha256"]))
        ref = np.asarray(session.run(None, {name: x})[0]).reshape(6)
        got = np.asarray(runner.run(x)[0]).reshape(6)
        if not np.isfinite(ref).all() or not np.isfinite(got).all():
            raise ValueError("Nonfinite parity logits")
        references.append(ref); observed.append(got)
    ref, got = np.stack(references), np.stack(observed)
    delta = np.abs(ref - got)
    return {"schema": "ecg_training_only_parity_v1", "samples": len(rows),
            "folds": sorted({str(row["fold"]) for row in rows}),
            "class_order": ["SR", "ST", "SB", "SVTA", "AFIB", "AFL"],
            "manifest_sha256": sha256_file(manifest), "source_fp32_onnx_sha256": sha256_file(source),
            "normalization_sha256": expected_norm, "actual_precision_evidence": actual,
            "max_abs_logit_difference": float(delta.max()),
            "mean_abs_logit_difference": float(delta.mean()),
            "top1_agreement": float((ref.argmax(1) == got.argmax(1)).mean()),
            "threshold_status": "NOT DEFINED; compare against a separately registered protocol"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--cohort-root", type=Path)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--precision", choices=("fp16", "int8_qdq", "mixed_qdq"), required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    result = parity(a.manifest, a.model, a.precision, a.engine, a.cohort_root)
    payload = json.dumps(result, indent=2)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__": main()
