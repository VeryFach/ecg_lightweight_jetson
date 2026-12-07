"""Check that the public application dependencies and model artifacts are present."""
from pathlib import Path
from infer import HERE, MODELS, model_path


def main() -> None:
    for name in ("frozen/preprocessing.py", "frozen/preprocessing_config.json", "normalization_stats.json"):
        if not (HERE / name).is_file(): raise FileNotFoundError(name)
    for model in MODELS:
        for precision in ("fp32", "int8_qdq"):
            if not model_path(model, precision).is_file(): raise FileNotFoundError((model, precision))
    for model in ("dscnn_kd", "mobilenetv2_kd", "shufflenetv2_kd"):
        if not model_path(model, "mixed_qdq").is_file(): raise FileNotFoundError(model)
    print("Public package artifacts present")


if __name__ == "__main__": main()
