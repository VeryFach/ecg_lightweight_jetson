# Lightweight ECG inference on Jetson Orin Nano

Research companion to **Analisis Perbandingan Arsitektur Lightweight 2D melalui Knowledge Distillation dan Optimasi Presisi Inferensi untuk Klasifikasi Ritme EKG pada NVIDIA Jetson Orin Nano**. This repository compares compact 2D ECG classifiers, knowledge distilled (KD) students, and deployment precision on NVIDIA Jetson Orin Nano. It is a research prototype, not a clinically validated diagnostic system.

## Scope and status

The six released students are DSCNN, MobileNetV2Small, and ShuffleNetV2Small, each in natural and KD variants. The existing FP32 ONNX, INT8 QDQ ONNX, and three KD mixed QDQ graphs are included. KD refers to student training with a teacher signal; teacher checkpoints and the private training cohort are not included. Source ONNX graph type is distinct from actual TensorRT execution precision. A TensorRT claim requires an inspector sidecar bound to the exact engine and source ONNX, and the engine must pass convolution precision checks. Engine plans are device and TensorRT version specific and are not distributed.

| Architecture | Natural FP16 | Natural INT8 | KD FP16 | KD INT8 | KD mixed |
|---|---|---|---|---|---|
| DSCNN | Classification verified; benchmark verification pending | Pending | Pending | Pending | Pending |
| MobileNetV2Small | Pending | Pending | Pending | Pending | Pending |
| ShuffleNetV2Small | Pending | Pending | Pending | Pending | Nonconforming diagnostic; final pending |

All 15 cells are planned for physical deployment. The strict KD mixed convolution policy is DSCNN **6 FP16 / 7 INT8**, MobileNetV2 **11 FP16 / 29 INT8**, and ShuffleNetV2 **14 FP16 / 27 INT8**. The ShuffleNetV2 mixed diagnostic had **four unexpected FP32 convolution fallbacks**; it is not a conforming final engine. Aggregate counts alone do not prove selected layer mapping, so the public mixed verifier also maps the selected ONNX convolution names to live inspector layers and requires explicit FP16 execution evidence. An ambiguous or missing mapping fails verification.

The independently verified **DSCNN natural FP16** classification result on the 6,209-record test cohort is accuracy **0.924303** and Macro-F1 **0.804873**. The same-cohort FP32 ONNX CPU reference is accuracy **0.924464** and Macro-F1 **0.804826**; ONNX/TensorRT top-1 agreement is **99.8873%**. The earlier Macro-F1 of **0.03754** was invalid because the initial cohort evaluator omitted normalization. The corrected result applies the original seed-42/fold-01 training-only normalization. This evaluation is not described as fully blind. Jetson benchmarking ran, but its artifact bundle has not passed independent verification; no latency, power, throughput, or energy result is published here.

## Data and label contract

The source datasets are [*PTB-XL, a large publicly available electrocardiography dataset*](https://physionet.org/content/ptb-xl/1.0.3/), by Patrick Wagner, Nils Strodthoff, Ralf-Dieter Bousseljot, Wojciech Samek, and Tobias Schaeffter (published November 9, 2022; version 1.0.3; [original paper](https://doi.org/10.1038/s41597-020-0495-6)), and [*A large scale 12-lead electrocardiogram database for arrhythmia study*](https://physionet.org/content/ecg-arrhythmia/1.0.0/) (Zheng, Guo, and Chu, PhysioNet, 2022; version 1.0.0; [original paper](https://doi.org/10.1038/s41598-020-59821-7)). Obtain records under the datasets' terms; this repository contains no ECG records or UID-level predictions.

The registered class indices are **0 SR**, **1 ST**, **2 SB**, **3 SVTA**, **4 AFIB**, **5 AFL**. The UI uses display aliases SINUS, STACH, SBRAD, SVTA, AFIB, AFL. Preserve indices when comparing logits. Raw records must supply the canonical 12 leads. PTB-XL inputs are 500 Hz; Zheng inputs are resampled to 500 Hz. A 0.5–40 Hz fourth-order Butterworth bandpass precedes the frozen three-resolution Hann STFT (128/96, 256/192, 512/384 window/overlap). Log magnitudes are resized and padded to 64×64, then averaged into one float32 tensor `[12,64,64]`.

`infer.normalized_input` applies the **single shared** channel-wise training-fold mean and standard deviation from `normalization_stats.json` exactly once and returns finite, contiguous **float32 NCHW `[1,12,64,64]`**. The stats file records training folds 3–10 and 49,714 training records; the six published model variants use this same frozen bundle. Do not pre-normalize tensors passed to the CLI, UI, evaluator, or benchmark. The published ONNX files and normalization file were hash checked against the latest deployment release and left unchanged. Their SHA-256 values are recorded in `docs/artifact_hashes.sha256`.

## Installation and application

Use Python 3.11 with `python -m pip install -r requirements-ui.txt` for host ONNX CPU inference and the Streamlit UI. On Jetson, use a JetPack image with a matching TensorRT Python API, CUDA, PyCUDA, `trtexec`, and `tegrastats`. Run `python verify.py` to check required package artifacts. Native CPU inference:

```sh
python infer.py --model dscnn_natural --precision fp32 --tensor /path/to/unnormalized_fused.npy
python infer.py --model dscnn_natural --precision int8_qdq --record /path/to/record --source PTBXL
python -m streamlit run app.py --server.address=0.0.0.0
```

The app accepts individual PTB-XL or ECG Arrhythmia records, an upload ZIP, or an unnormalized fused tensor. No example ECG records are bundled. Its TensorRT UI path is exposed only when an INT8 plan and matching inspector evidence exist. CPU inference runs the source ONNX through ONNX Runtime; its precision label describes the graph, not a TensorRT engine.

For a Jetson container, select a **locally compatible JetPack base image**; the Dockerfile deliberately has no universal base tag. Build on the physical Jetson with the device's matching image:

```sh
docker build --build-arg JETSON_BASE=<compatible-jetpack-image> -t ecg-orin .
mkdir -p device_output
docker run --rm --runtime nvidia --network host --user "$(id -u):$(id -g)" --group-add video \
  --mount type=bind,src="$(pwd)/device_output",dst=/opt/ecg-orin-six/device_output \
  --mount type=bind,src=/proc/device-tree,dst=/proc/device-tree,readonly \
  ecg-orin
```

The bind-mounted output directory must be writable by the selected host UID/GID; outputs then retain that ownership. Add the device-access groups required by the specific JetPack installation. Bind private data separately as read-only; keep it outside this Git repository. The `/proc/device-tree` mount supports physical device identity checks. Run `docker version` and the build on the actual compatible Jetson; this repository has no host-only substitute for that validation.

The equivalent checked shell entry point is `ECG_JETSON_BASE=<compatible-jetpack-image> bash scripts/run_jetson.sh`. Set `ECG_OUTPUT_DIR` to move host-owned output artifacts to another writable directory. The script requires the physical device tree and does not hard-code a machine-specific path.

## Engine construction and precision verification

On the Jetson, with `trtexec` and TensorRT Python available:

```sh
python deployment.py build --model dscnn_natural --precision fp16 \
  --engine device_output/engines/dscnn_natural_fp16.plan
python deployment.py verify --model dscnn_natural --precision fp16 \
  --engine device_output/engines/dscnn_natural_fp16.plan
```

`build` records source and engine hashes and raw TensorRT inspector JSON in a sidecar. `verify` reinspects the live engine and rejects unknown, FP32, or wrong-precision convolution evidence. `--precision int8_qdq` uses the existing QDQ source. Verify calibration range and quality separately for each INT8 graph; a successful build is not classification validation. `mixed_qdq` is KD-only; selected convolution identities are in `docs/mixed_policy_nodes.json`. The verifier requires exact counts and unambiguous, explicitly FP16 selected-layer evidence. Never infer actual precision from a build flag or filename.

## Classification evaluation

Supply a CSV or JSON cohort manifest with the schema in `evaluation/cohort_schema.py`. Each row binds a UID, source, fold, label, unnormalized `.npy` tensor path and SHA-256, frozen preprocessing version, normalization SHA-256, and split provenance. Paths resolve relative to the manifest or `--cohort-root`, are constrained to that root, and may be supplied via environment variables in shell commands. Keep manifests and tensors private. Example:

```sh
python -m evaluation.evaluate --manifest "$COHORT_MANIFEST" --cohort-root "$COHORT_ROOT" \
  --model dscnn_natural --backend onnx --precision fp32 --output device_output/onnx_summary.json
python -m evaluation.evaluate --manifest "$COHORT_MANIFEST" --cohort-root "$COHORT_ROOT" \
  --model dscnn_natural --backend tensorrt --precision fp16 \
  --engine device_output/engines/dscnn_natural_fp16.plan --output device_output/trt_summary.json
```

Use the same manifest and input tensor hashes for ONNX and TensorRT comparisons. The evaluator checks each tensor and normalization provenance, applies normalization once, and writes aggregate metrics without UID-level outputs. The fold, patient split, label mapping, and data rights remain the researcher's responsibility.

For numerical parity before cohort testing, use a manifest restricted to **one training fold in 3–10** and run `python -m evaluation.training_parity --manifest "$TRAIN_MANIFEST" --cohort-root "$TRAIN_ROOT" --model dscnn_natural --precision fp16 --engine device_output/engines/dscnn_natural_fp16.plan`. It compares source FP32 ONNX and the verified TensorRT engine on the same normalized inputs and reports logit differences and top-1 agreement. Pass/fail tolerances must come from a separately registered protocol; this command does not invent them.

## Physical benchmarking and verification

Benchmark only on a physical Jetson with an inspector-verified engine, a private unnormalized test tensor, and a verified module power rail scope:

```sh
python -m benchmark.run --model dscnn_natural --precision fp16 \
  --engine device_output/engines/dscnn_natural_fp16.plan \
  --tensor "$BENCH_TENSOR" --tensor-sha256 "$BENCH_TENSOR_SHA256" \
  --rail VDD_IN --rail-scope "verified module input rail" \
  --output device_output/benchmark.json
```

The runner performs warmup, then measures CUDA-event **model-only** latency and wall-clock **transfer-inclusive** inference latency separately, with throughput derived from each mean. It captures idle and active `tegrastats` samples and computes gross and idle-subtracted module energy per inference only when sample cadence and rail gates pass. Record the JetPack/TensorRT version, clock and power mode, ambient conditions, engine SHA-256, and physical device identity with the retained private run evidence. The measurements are module power, not isolated GPU power.

The runner writes a `ecg_benchmark_artifacts_v1` manifest beside the result automatically. Verify it with `python -m benchmark.verify device_output/benchmark.json.manifest.json`. The verifier resolves paths from the manifest, checks each file hash and size, recomputes latency summaries from raw samples and energy from raw telemetry, and fails closed on incomplete evidence. Keep raw telemetry and manifests under ignored `device_output/` unless publication has been separately reviewed.

## Repository layout

- `app.py`, `ui_backend.py`, `infer.py`: Streamlit UI and CPU ONNX inference.
- `frozen/`, `normalization_stats.json`: checkpoint-compatible preprocessing.
- `models/`: previously published ONNX source graphs.
- `deployment.py`, `tensorrt_runner.py`: Jetson engine build, inspection, and execution.
- `evaluation/`: private-manifest cohort and same-cohort ONNX/TensorRT evaluation.
- `benchmark/`: physical timing, telemetry, energy, and artifact verification.
- `tests/`: local regression checks.
- `scripts/run_jetson.sh`: physical container entry point with explicit paths and mounts.
- `docs/`: artifact hashes and deployment status.

## Limits

Only DSCNN natural FP16 classification and the same-cohort ONNX comparison above are independently verified. The remaining matrix cells and benchmark numbers are pending or nonconforming as marked. Local host tests cannot establish physical Jetson performance or clinical validity. The source ECG datasets, teacher weights, training fixtures, calibration tensors, private approval records, and device-specific engines are not distributed. No new third-party model or dataset artifact is added by this update; confirm rights before redistributing any additional artifacts.
