"""CPU reference inference for a frozen raw ECG or fused STFT tensor."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np


HERE = Path(__file__).resolve().parent
CLASSES = ('SR', 'ST', 'SB', 'SVTA', 'AFIB', 'AFL')
DISPLAY = ('SINUS', 'STACH', 'SBRAD', 'SVTA', 'AFIB', 'AFL')
MODELS = ('dscnn_natural', 'dscnn_kd', 'mobilenetv2_natural', 'mobilenetv2_kd',
          'shufflenetv2_natural', 'shufflenetv2_kd')


def record_steps(base: Path, source: str) -> dict:
    """Return the exact model tensor and intermediate views for one ECG."""
    from frozen import preprocessing

    config = json.loads((HERE / 'frozen/preprocessing_config.json').read_text(encoding='utf-8'))
    if source == 'PTBXL':
        filtered, rate, raw, raw_rate = preprocessing.ptb_signal(base, config, with_raw=True)
    elif source == 'ZHENG':
        filtered, rate, raw, raw_rate = preprocessing.zheng_signal(base, config, with_raw=True)
    else:
        raise ValueError('Expected PTBXL or ZHENG')
    if rate != 500 or filtered.shape != (5000, 12) or not np.isfinite(filtered).all():
        raise ValueError('Expected finite 10-second, 500 Hz, 12-lead filtered ECG')
    fused, maps = preprocessing.representation_maps(filtered, rate)
    return {'raw': raw, 'raw_rate': raw_rate, 'filtered': filtered,
            'rate': rate, 'maps': maps, 'fused': fused}


def fused_from_record(base: Path, source: str) -> np.ndarray:
    return record_steps(base, source)['fused']


def normalized_input(fused: np.ndarray) -> np.ndarray:
    if fused.shape != (12, 64, 64) or fused.dtype != np.float32 or not np.isfinite(fused).all():
        raise ValueError('Expected unnormalized fused STFT float32 [12,64,64]')
    stats = json.loads((HERE / 'normalization_stats.json').read_text(encoding='utf-8'))
    mean = np.asarray(stats['mean'], dtype=np.float32).reshape(12, 1, 1)
    std = np.asarray(stats['std'], dtype=np.float32).reshape(12, 1, 1)
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError('Invalid normalization statistics')
    normalized = ((fused - mean) / std).astype(np.float32)
    return np.ascontiguousarray(normalized[None])


def model_path(model: str, precision: str) -> Path:
    if model not in MODELS:
        raise ValueError(f'Unknown model: {model}')
    if precision == 'int8_qdq':
        return HERE / f'models/int8_qdq/{model}_s8s8_minmax.onnx'
    if precision == 'fp32':
        return HERE / f'models/fp32/{model}_seed42_fold01_fp32.onnx'
    if precision == 'fp16':
        return HERE / f'models/fp32/{model}_seed42_fold01_fp32.onnx'
    if precision == 'mixed_qdq' and model.endswith('_kd'):
        return HERE / f'models/graphs/{model}_mixed_explicit_qdq_fp16.onnx'
    raise ValueError(f'Unknown precision: {precision}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--precision', choices=('int8_qdq', 'mixed_qdq', 'fp32'), default='int8_qdq',
                        help='ONNX source graph; FP16 is available only as a TensorRT engine')
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--record', type=Path, help='Raw ECG basename without .hea/.dat/.mat')
    inputs.add_argument('--tensor', type=Path, help='Unnormalized fused [12,64,64] .npy')
    parser.add_argument('--source', choices=('PTBXL', 'ZHENG'), help='Required with --record')
    args = parser.parse_args()
    if args.record and not args.source:
        parser.error('--source is required with --record')
    if args.tensor and args.source:
        parser.error('--source applies only to --record')

    fused = fused_from_record(args.record, args.source) if args.record else np.load(args.tensor)
    x = normalized_input(fused)
    import onnxruntime as ort
    session = ort.InferenceSession(str(model_path(args.model, args.precision)),
                                   providers=['CPUExecutionProvider'])
    started = perf_counter()
    logits = np.asarray(session.run(None, {session.get_inputs()[0].name: x})[0])
    latency_ms = (perf_counter() - started) * 1000
    if logits.shape != (1, 6) or not np.isfinite(logits).all():
        raise RuntimeError('Model output is not finite [1,6] logits')
    shifted = logits[0] - logits[0].max()
    scores = np.exp(shifted) / np.exp(shifted).sum()
    index = int(scores.argmax())
    print(json.dumps({'model': args.model, 'source_graph': args.precision,
                      'backend': 'ONNX Runtime CPUExecutionProvider',
                      'input_shape': list(x.shape), 'class_index': index,
                      'class_code': CLASSES[index], 'display_label': DISPLAY[index],
                      'scores': {label: float(score) for label, score in zip(DISPLAY, scores)},
                      'logits': logits[0].tolist(), 'model_forward_ms': latency_ms}, indent=2))


if __name__ == '__main__':
    main()
