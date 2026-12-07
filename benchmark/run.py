"""Physical Jetson benchmark: CUDA model time, transfer-inclusive time and rail energy."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from benchmark.energy import calculate_energy
from benchmark.metrics import summarize_latency_ms
from benchmark.telemetry import TegrastatsSampler
from deployment import sha256, verify_engine
from evaluation.cohort_schema import load_validated_tensor
from infer import MODELS, model_path, normalized_input


def run(engine: Path, model: str, precision: str, tensor: Path, tensor_sha256: str,
        rail: str, rail_scope: str, seconds: int = 30, repeats: int = 200) -> dict:
    device_tree = Path("/proc/device-tree/model")
    if not device_tree.is_file() or b"orin nano" not in device_tree.read_bytes().lower():
        raise RuntimeError("Physical Jetson Orin Nano device tree is required")
    if seconds < 30 or repeats < 20:
        raise ValueError("At least 30 seconds and 20 timed inferences are required")
    actual = verify_engine(engine, model, precision, model_path(model, precision))
    x = normalized_input(load_validated_tensor(tensor, tensor_sha256))
    from tensorrt_runner import TensorRTEngineRunner
    runner = TensorRTEngineRunner(engine)
    for _ in range(20): runner.run_with_timings(x)
    idle = TegrastatsSampler(requested_rail=rail)
    idle.start()
    try: time.sleep(seconds)
    finally: idle_capture = idle.stop()
    active = TegrastatsSampler(requested_rail=rail)
    gpu, wall = [], []
    active.start()
    start = time.monotonic()
    try:
        while len(gpu) < repeats or time.monotonic() - start < seconds:
            _, cuda_ms, inclusive_ms = runner.run_with_timings(x)
            gpu.append(cuda_ms)
            wall.append(inclusive_ms)
    finally: active_capture = active.stop()
    energy = calculate_energy(idle_capture, active_capture, rail, len(gpu), rail_scope)
    return {"schema": "ecg_physical_benchmark_v1", "device_tree_model": device_tree.read_bytes().decode("utf-8", "replace").strip("\x00"),
            "engine_sha256": sha256(engine),
            "source_onnx_sha256": sha256(model_path(model, precision)),
            "input_tensor_sha256": tensor_sha256, "model": model,
            "requested_precision": precision, "actual_precision_evidence": actual,
            "model_only_cuda_event_ms": summarize_latency_ms(gpu),
            "transfer_inclusive_wall_ms": summarize_latency_ms(wall),
            "model_only_cuda_event_samples_ms": gpu,
            "transfer_inclusive_wall_samples_ms": wall,
            "idle_tegrastats": idle_capture, "active_tegrastats": active_capture,
            "module_power_and_energy": energy}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--precision", choices=("fp16", "int8_qdq", "mixed_qdq"), required=True)
    p.add_argument("--tensor", type=Path, required=True, help="Unnormalized fused STFT .npy")
    p.add_argument("--tensor-sha256", required=True)
    p.add_argument("--rail", default="VDD_IN")
    p.add_argument("--rail-scope", required=True, help="Document verified module rail scope")
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--repeats", type=int, default=200)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = run(a.engine, a.model, a.precision, a.tensor, a.tensor_sha256,
                 a.rail, a.rail_scope, a.seconds, a.repeats)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    digest = hashlib.sha256(a.output.read_bytes()).hexdigest()
    artifact_manifest = {"schema": "ecg_benchmark_artifacts_v1", "result": a.output.name,
                         "files": [{"path": a.output.name, "size_bytes": a.output.stat().st_size,
                                    "sha256": digest}]}
    a.output.with_suffix(a.output.suffix + ".manifest.json").write_text(
        json.dumps(artifact_manifest, indent=2) + "\n", encoding="utf-8")
    print(a.output)


if __name__ == "__main__": main()
