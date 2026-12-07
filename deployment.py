"""Build and inspect local Jetson TensorRT plans; reject unsupported precision claims."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from infer import HERE, MODELS, model_path

MIXED_COUNTS = {"dscnn_kd": (6, 7), "mobilenetv2_kd": (11, 29),
                "shufflenetv2_kd": (14, 27)}  # FP16, INT8 convolutions


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _precision(layer: dict) -> str:
    for key in ("Precision", "precision", "ComputePrecision"):
        value = str(layer.get(key, "")).lower()
        if "int8" in value: return "INT8"
        if "fp16" in value or "float16" in value or "half" in value: return "FP16"
        if "fp32" in value or "float32" in value or value == "float": return "FP32"
    weights = str((layer.get("Weights") or {}).get("Type", "")).lower()
    tensors = (layer.get("Inputs") or []) + (layer.get("Outputs") or [])
    formats = " ".join(str(t.get("Format/Datatype", "")) for t in tensors if isinstance(t, dict)).lower()
    for name, hints in (("INT8", ("int8",)), ("FP16", ("half", "fp16", "float16")),
                        ("FP32", ("float", "fp32", "float32"))):
        if any(h in weights for h in hints) and any(h in formats for h in hints):
            return name
    return "UNKNOWN"


def inspect(engine: Path) -> dict:
    import tensorrt as trt
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    parsed = runtime.deserialize_cuda_engine(engine.read_bytes())
    if parsed is None: raise RuntimeError("TensorRT could not deserialize engine")
    raw = parsed.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    document = json.loads(raw)
    layers = document.get("Layers") if isinstance(document, dict) else document
    if not isinstance(layers, list): raise RuntimeError("Unsupported inspector JSON schema")
    counts = {k: 0 for k in ("FP16", "INT8", "FP32", "UNKNOWN")}
    convs = []
    for layer in layers:
        if not isinstance(layer, dict): raise RuntimeError("Malformed inspector layer")
        if "convolution" in str(layer.get("LayerType", layer.get("Type", ""))).lower():
            precision = _precision(layer)
            counts[precision] += 1
            convs.append({"name": layer.get("Name"), "observed_precision": precision})
    if not convs: raise RuntimeError("Inspector exposed no convolution layers")
    return {"schema": "ecg_engine_inspection_v1", "engine_sha256": sha256(engine),
            "convolution_counts": counts, "convolutions": convs, "raw_inspector": document}


def verify_mixed_policy(model: str, document: dict | list) -> None:
    policies = json.loads((HERE / "docs/mixed_policy_nodes.json").read_text(encoding="utf-8"))
    selected = policies.get(model)
    if not isinstance(selected, list) or len(selected) != MIXED_COUNTS[model][0] or len(set(selected)) != len(selected):
        raise ValueError("Mixed selected-node policy is incomplete")
    layers = document.get("Layers") if isinstance(document, dict) else document
    matched = set()
    for node in selected:
        hits = [layer for layer in layers if node in json.dumps(layer, ensure_ascii=False)]
        if len(hits) != 1 or "convolution" not in str(hits[0].get("LayerType", hits[0].get("Type", ""))).lower():
            raise ValueError(f"Mixed selected convolution lacks unique inspector mapping: {node}")
        layer = hits[0]
        identity = layer.get("Name")
        if identity in matched: raise ValueError("Two selected nodes map to one engine layer")
        matched.add(identity)
        explicit = str(layer.get("Precision", layer.get("ExecutionPrecision", ""))).lower()
        if explicit not in ("fp16", "float16", "half") or _precision(layer) != "FP16":
            raise ValueError(f"Selected convolution is not explicitly inspected as FP16: {node}")


def verify_engine(engine: Path, model: str, requested: str, source: Path | None = None) -> str:
    """Require an inspector sidecar bound to the exact engine and source graph."""
    source = source or model_path(model, requested)
    evidence = json.loads(engine.with_suffix(engine.suffix + ".inspection.json").read_text(encoding="utf-8"))
    if (evidence.get("schema") != "ecg_engine_inspection_v1" or
        evidence.get("engine_sha256") != sha256(engine) or
        evidence.get("source_onnx_sha256") != sha256(source) or
        evidence.get("model") != model or evidence.get("requested_precision") != requested):
        raise ValueError("Inspector evidence does not bind this engine, model and source ONNX")
    counts = evidence.get("convolution_counts", {})
    if not isinstance(counts, dict) or sum(counts.get(k, 0) for k in ("FP16", "INT8", "FP32", "UNKNOWN")) <= 0:
        raise ValueError("No inspected convolution evidence")
    if counts.get("UNKNOWN", 0) or counts.get("FP32", 0):
        raise ValueError("Unknown or FP32 convolution fallback; engine is nonconforming")
    if requested == "fp16":
        okay = counts.get("FP16", 0) > 0 and counts.get("INT8", 0) == 0
    elif requested == "int8_qdq":
        okay = counts.get("INT8", 0) > 0 and counts.get("FP16", 0) == 0
    elif requested == "mixed_qdq":
        okay = (model in MIXED_COUNTS and
                (counts.get("FP16"), counts.get("INT8")) == MIXED_COUNTS[model])
    else:
        okay = False
    if not okay: raise ValueError("Convolution precision or mixed layer policy does not conform")
    live = inspect(engine)
    if (live["convolution_counts"] != counts or
            live["convolutions"] != evidence.get("convolutions")):
        raise ValueError("Saved inspector evidence differs from live engine inspection")
    if requested == "mixed_qdq": verify_mixed_policy(model, live["raw_inspector"])
    return f"TensorRT inspector confirmed {counts['FP16']} FP16 / {counts['INT8']} INT8 convolutions"


def build(model: str, precision: str, engine: Path, trtexec: str) -> dict:
    if precision not in ("fp16", "int8_qdq", "mixed_qdq"):
        raise ValueError("Engine build requires fp16, int8_qdq or mixed_qdq")
    source = model_path(model, precision)
    if not source.is_file(): raise FileNotFoundError(source)
    engine.parent.mkdir(parents=True, exist_ok=True)
    command = [trtexec, f"--onnx={source}", f"--saveEngine={engine}",
               "--minShapes=input:1x12x64x64", "--optShapes=input:1x12x64x64",
               "--maxShapes=input:1x12x64x64", "--profilingVerbosity=detailed"]
    command.append("--fp16" if precision == "fp16" else "--int8")
    if precision == "mixed_qdq": command.append("--fp16")
    subprocess.run(command, check=True)
    evidence = inspect(engine)
    evidence.update({"source_onnx_sha256": sha256(source), "model": model,
                     "requested_precision": precision})
    sidecar = engine.with_suffix(engine.suffix + ".inspection.json")
    sidecar.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    verify_engine(engine, model, precision, source)
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "inspect", "verify"))
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--precision", choices=("fp16", "int8_qdq", "mixed_qdq"), required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--trtexec", default="trtexec")
    args = parser.parse_args()
    if args.action == "build": result = build(args.model, args.precision, args.engine, args.trtexec)
    elif args.action == "inspect": result = inspect(args.engine)
    else: result = {"actual_precision": verify_engine(args.engine, args.model, args.precision)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
