"""Verify a self-contained benchmark result against its artifact manifest."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from benchmark.metrics import summarize_latency_ms
from deployment import sha256


def resolve_member(root: Path, reference: str) -> Path:
    path = (root / reference).resolve()
    try: path.relative_to(root.resolve())
    except ValueError as exc: raise ValueError("Manifest member escapes artifact root") from exc
    return path


def verify(manifest: Path) -> dict:
    root = manifest.resolve().parent
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("schema") != "ecg_benchmark_artifacts_v1" or not isinstance(data.get("files"), list):
        raise ValueError("Unexpected artifact manifest schema")
    seen = set()
    for item in data["files"]:
        path = resolve_member(root, item["path"])
        if path in seen: raise ValueError("Duplicate artifact")
        seen.add(path)
        if not path.is_file() or path.stat().st_size != item["size_bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"Artifact missing or hash/size mismatch: {item['path']}")
    result_path = resolve_member(root, data["result"])
    if result_path not in seen: raise ValueError("Benchmark result is not bound by manifest")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("schema") != "ecg_physical_benchmark_v1": raise ValueError("Benchmark schema mismatch")
    if "orin nano" not in str(result.get("device_tree_model", "")).lower():
        raise ValueError("Physical Orin Nano identity is missing")
    for field in ("engine_sha256", "source_onnx_sha256", "input_tensor_sha256"):
        value = result.get(field)
        if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
            raise ValueError(f"Missing artifact identity: {field}")
    for key in ("model_only_cuda_event_ms", "transfer_inclusive_wall_ms"):
        summary = result.get(key, {})
        samples_key = key.replace("_ms", "_samples_ms")
        samples = result.get(samples_key)
        if summary.get("status") != "PASS" or summary.get("sample_count", 0) < 20:
            raise ValueError(f"{key} incomplete")
        if not isinstance(samples, list) or len(samples) != summary["sample_count"]:
            raise ValueError(f"{key} raw sample count mismatch")
        computed = summarize_latency_ms(samples)
        for field in ("mean", "p50", "p95", "p99", "throughput_inferences_per_second"):
            if not isinstance(summary.get(field), (int, float)) or not math.isfinite(summary[field]):
                raise ValueError(f"{key}.{field} invalid")
            if not math.isclose(summary[field], computed[field], rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError(f"{key}.{field} differs from raw samples")
        if not math.isclose(summary["throughput_inferences_per_second"], 1000 / summary["mean"], rel_tol=1e-6):
            raise ValueError(f"{key} throughput inconsistent")
    energy = result.get("module_power_and_energy", {})
    if energy.get("ENERGY_STATUS") != "PASS" or energy.get("POWER_STATUS") != "PASS":
        raise ValueError("Power or energy evidence incomplete")
    from benchmark.energy import calculate_energy
    recomputed = calculate_energy(result["idle_tegrastats"], result["active_tegrastats"],
                                  energy["power_rail"], energy["inference_count"], energy["power_rail_scope"])
    for key in ("gross_energy_j", "incremental_energy_j", "gross_energy_per_inference_j",
                "incremental_energy_per_inference_j"):
        if not isinstance(energy.get(key), (int, float)) or not math.isclose(
                energy[key], recomputed[key], rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(f"{key} differs from raw telemetry")
    return {"status": "PASS", "artifact_count": len(seen), "result_sha256": sha256(result_path)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    print(json.dumps(verify(p.parse_args().manifest), indent=2))


if __name__ == "__main__": main()
