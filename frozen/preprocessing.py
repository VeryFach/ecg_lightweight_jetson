"""Raw 12-lead ECG to the frozen three-resolution fused STFT representation."""

from pathlib import Path

import numpy as np
from scipy import ndimage, signal
from scipy import io as sio


LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
RESOLUTIONS = [("short", 128, 96), ("base", 256, 192), ("long", 512, 384)]


def resize_pad_64(arr):
    scale = min(64 / arr.shape[0], 64 / arr.shape[1])
    resized = ndimage.zoom(arr, zoom=(scale, scale), order=1)[:64, :64]
    output = np.zeros((64, 64), dtype=np.float32)
    row = (64 - resized.shape[0]) // 2
    col = (64 - resized.shape[1]) // 2
    output[row:row + resized.shape[0], col:col + resized.shape[1]] = resized
    return output


def canonical(name, aliases):
    return aliases.get(name, name)


def bandpass(data, fs, cfg):
    sos = signal.butter(int(cfg["butterworth_order"]), cfg["bandpass_hz"], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, data, axis=0)


def ptb_signal(path: Path, cfg, with_raw=False):
    import wfdb

    record = wfdb.rdrecord(str(path))
    raw = np.asarray(record.p_signal, dtype=np.float64)
    fs = int(record.fs)
    names = [canonical(name, cfg["lead_aliases"]) for name in record.sig_name]
    index = {name: i for i, name in enumerate(names)}
    if fs != 500 or set(LEADS) - set(index):
        raise ValueError(f"Invalid PTB-XL rate/leads: {path}")
    ordered = raw[:, [index[lead] for lead in LEADS]]
    if not np.isfinite(ordered).all():
        raise ValueError(f"Nonfinite PTB-XL signal: {path}")
    filtered = bandpass(ordered, fs, cfg)
    return (filtered, fs, ordered, fs) if with_raw else (filtered, fs)


def parse_header_for_mat(path: Path):
    lines = path.with_suffix(".hea").read_text(encoding="utf-8", errors="replace").splitlines()
    first = lines[0].split()
    fs, n_sig = int(float(first[2])), int(float(first[1]))
    signal_lines = lines[1:1 + n_sig]
    if len(first) > 4 and first[-1] in {"I", "II", "III", "aVR", "aVL", "aVF", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"}:
        signal_lines = [lines[0], *lines[1:n_sig]]
    names, gains = [], []
    for line in signal_lines:
        parts = line.split()
        names.append(parts[-1])
        token = next((part for part in parts if "/mV" in part), "1000/mV")
        gains.append(float(token.split("/", 1)[0]))
    return fs, names, gains


def zheng_signal(path: Path, cfg, with_raw=False):
    fs, names, gains = parse_header_for_mat(path)
    mat = sio.loadmat(path.with_suffix(".mat"))
    if "val" not in mat:
        raise ValueError(f"Missing val array: {path}")
    digital = np.asarray(mat["val"], dtype=np.float64)
    if digital.shape[0] != len(names):
        raise ValueError(f"Lead count mismatch: {path}")
    raw = (digital / np.asarray(gains, dtype=np.float64).reshape(-1, 1)).T
    names = [canonical(name, cfg["lead_aliases"]) for name in names]
    index = {name: i for i, name in enumerate(names)}
    if set(LEADS) - set(index):
        raise ValueError(f"Missing Zheng leads: {path}")
    ordered = raw[:, [index[lead] for lead in LEADS]]
    if not np.isfinite(ordered).all():
        raise ValueError(f"Nonfinite Zheng signal: {path}")
    raw, original_fs = ordered, fs
    if fs != 500:
        n_samples = int(round(ordered.shape[0] * 500 / fs))
        ordered = signal.resample_poly(ordered, 500, fs, axis=0)[:n_samples]
    filtered = bandpass(ordered, 500, cfg)
    return (filtered, 500, raw, original_fs) if with_raw else (filtered, 500)


def representation_maps(filtered, fs):
    maps = {}
    for name, nperseg, noverlap in RESOLUTIONS:
        _, _, zxx = signal.stft(filtered.T, fs=fs, window="hann", nperseg=nperseg,
                                noverlap=noverlap, nfft=None, boundary=None, padded=False, axis=-1)
        magnitude = np.log1p(np.abs(zxx))
        maps[name] = np.stack([resize_pad_64(magnitude[lead]) for lead in range(12)], axis=0)
    fused = (maps["short"] + maps["base"] + maps["long"]) / np.float32(3)
    if fused.shape != (12, 64, 64) or not np.isfinite(fused).all():
        raise ValueError("Invalid fused tensor")
    return fused.astype(np.float32), maps


def representation(filtered, fs):
    fused, maps = representation_maps(filtered, fs)
    return fused, maps["base"]
