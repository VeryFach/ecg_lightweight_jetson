"""Input handling and inference shared by the standalone Streamlit UI."""

from __future__ import annotations

import io
import csv
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile, ZipFile

import numpy as np

from infer import CLASSES, DISPLAY, MODELS, model_path, record_steps


HERE = Path(__file__).resolve().parent
RECORD_NAME = re.compile(r"[A-Za-z0-9_-]+\Z")
HEADER_LIMIT = 128 * 1024
SIGNAL_LIMIT = 16 * 1024 * 1024
ZIP_LIMIT = 32 * 1024 * 1024
ZIP_TOTAL_LIMIT = 64 * 1024 * 1024


@dataclass(frozen=True)
class UploadedRecord:
    record_id: str
    source: str
    header_name: str
    header_bytes: bytes
    signal_name: str
    signal_bytes: bytes
    reference_label: str = ""


def demo_records() -> list[tuple[str, Path]]:
    records = []
    for header in sorted((HERE / "raw").glob("*/*.hea")):
        source = "PTBXL" if header.parent.name.startswith("PTBXL_") else "ZHENG"
        records.append((source, header.with_suffix("")))
    return records


def uploaded_steps(header_name: str, header_bytes: bytes, signal_name: str,
                   signal_bytes: bytes, source: str) -> dict:
    """Accept only a same-stem, local two-file ECG record."""
    extension = ".dat" if source == "PTBXL" else ".mat" if source == "ZHENG" else None
    if extension is None:
        raise ValueError("Sumber harus PTBXL atau ZHENG")
    header_path = Path(header_name)
    signal_path = Path(signal_name)
    if (header_path.name != header_name or signal_path.name != signal_name
            or header_path.suffix.lower() != ".hea" or signal_path.suffix.lower() != extension
            or header_path.stem != signal_path.stem or not RECORD_NAME.fullmatch(header_path.stem)):
        raise ValueError("Unggah .hea dan file sinyal dengan nama dasar yang sama")
    if not header_bytes or len(header_bytes) > HEADER_LIMIT:
        raise ValueError("Header ECG kosong atau melebihi 128 KiB")
    if not signal_bytes or len(signal_bytes) > SIGNAL_LIMIT:
        raise ValueError("File sinyal kosong atau melebihi 16 MiB")
    try:
        lines = header_bytes.decode("utf-8", errors="replace").splitlines()
        first = lines[0].split()
        count = int(first[1])
        if first[0] != header_path.stem or count != 12 or len(lines) < count + 1:
            raise ValueError("Header ECG harus berisi 12 lead dan nama rekaman yang sesuai")
        referenced = {line.split()[0] for line in lines[1:count + 1]}
        if referenced != {signal_name}:
            raise ValueError("Header ECG harus merujuk hanya ke file sinyal yang diunggah")
    except (IndexError, UnicodeError, TypeError) as exc:
        raise ValueError("Format header ECG tidak valid") from exc
    with tempfile.TemporaryDirectory(prefix="ecg-orin-ui-") as directory:
        base = Path(directory) / header_path.stem
        base.with_suffix(".hea").write_bytes(header_bytes)
        base.with_suffix(extension).write_bytes(signal_bytes)
        return record_steps(base, source)


def uploaded_fused(header_name: str, header_bytes: bytes, signal_name: str,
                   signal_bytes: bytes, source: str) -> np.ndarray:
    return uploaded_steps(header_name, header_bytes, signal_name, signal_bytes, source)['fused']


def zip_records(data: bytes) -> list[UploadedRecord]:
    """Read up to eight root-level ECG pairs, with optional reference manifest."""
    if not data or len(data) > ZIP_LIMIT:
        raise ValueError("ZIP kosong atau melebihi 32 MiB")
    try:
        with ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            if not 2 <= len(infos) <= 17:
                raise ValueError("ZIP harus berisi 1–8 pasangan ECG, dengan manifest.csv opsional")
            files = {}
            seen = set()
            total = 0
            for info in infos:
                name = info.filename
                suffix = Path(name).suffix.lower()
                if (info.is_dir() or '/' in name or '\\' in name or ':' in name
                        or name.startswith('.') or '\x00' in name
                        or name.casefold() in seen
                        or (name != 'manifest.csv' and
                            (suffix not in ('.hea', '.dat', '.mat') or not RECORD_NAME.fullmatch(Path(name).stem)))):
                    raise ValueError("ZIP hanya boleh berisi file ECG bernama aman di akar arsip")
                if info.create_system == 3 and (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("ZIP tidak boleh berisi symlink")
                seen.add(name.casefold())
                limit = 256 * 1024 if name == 'manifest.csv' else HEADER_LIMIT if suffix == '.hea' else SIGNAL_LIMIT
                if not 0 < info.file_size <= limit or info.compress_size == 0 or info.file_size > 100 * info.compress_size:
                    raise ValueError(f"Ukuran atau rasio kompresi tidak aman: {name}")
                total += info.file_size
                if total > ZIP_TOTAL_LIMIT:
                    raise ValueError("Isi ZIP melebihi 64 MiB")
                files[name] = archive.read(info)
    except (BadZipFile, RuntimeError, NotImplementedError) as exc:
        raise ValueError("ZIP rusak atau bukan arsip ZIP") from exc

    manifest = files.pop('manifest.csv', None)
    if manifest is None:
        headers = sorted(name for name in files if name.lower().endswith('.hea'))
        rows = []
        for header in headers:
            stem = Path(header).stem
            signals = [name for name in (stem + '.dat', stem + '.mat') if name in files]
            if len(signals) != 1:
                raise ValueError(f"Pasangan .dat/.mat untuk {header} harus tepat satu")
            signal = signals[0]
            rows.append((stem, 'PTBXL' if signal.endswith('.dat') else 'ZHENG', header, signal, ''))
    else:
        try:
            reader = csv.DictReader(io.StringIO(manifest.decode('utf-8-sig')))
            required = {'record_id', 'dataset_source', 'header_file', 'signal_file'}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError("manifest.csv memerlukan record_id,dataset_source,header_file,signal_file")
            rows = [(row['record_id'], row['dataset_source'], row['header_file'], row['signal_file'],
                     row.get('reference_label', '')) for row in reader]
        except UnicodeDecodeError as exc:
            raise ValueError("manifest.csv harus berupa UTF-8") from exc
    if not 1 <= len(rows) <= 8:
        raise ValueError("ZIP harus memuat 1–8 rekaman")
    records = []
    used = set()
    for stem, source, header, signal, label in rows:
        if (not isinstance(stem, str) or not isinstance(header, str)
                or not isinstance(signal, str) or not isinstance(label, str)
                or source not in ('PTBXL', 'ZHENG') or not RECORD_NAME.fullmatch(stem)
                or header != stem + '.hea'
                or signal != stem + ('.dat' if source == 'PTBXL' else '.mat')
                or label not in ('', *CLASSES)
                or header not in files or signal not in files
                or header in used or signal in used):
            raise ValueError(f"Pasangan atau manifest ECG tidak valid: {stem}")
        used.update((header, signal))
        records.append(UploadedRecord(stem, source, header, files[header], signal, files[signal], label))
    if used != set(files):
        raise ValueError("ZIP berisi file yang tidak dipasangkan dalam manifest")
    return records


def uploaded_tensor(data: bytes) -> np.ndarray:
    if not data:
        raise ValueError("File tensor kosong")
    tensor = np.load(io.BytesIO(data), allow_pickle=False)
    if tensor.shape != (12, 64, 64) or tensor.dtype != np.float32:
        raise ValueError("Tensor harus STFT fusi sebelum normalisasi, float32 [12,64,64]")
    return tensor


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / exp.sum()


def predict(x: np.ndarray, model: str, precision: str, backend: str,
            session=None) -> dict:
    if model not in MODELS or precision not in ("fp32", "int8_qdq", "mixed_qdq", "fp16"):
        raise ValueError("Model atau presisi tidak dikenal")
    if x.shape != (1, 12, 64, 64) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Input model harus float32 [1,12,64,64] dan finite")
    if backend == "ONNX Runtime CPU":
        if precision == "fp16":
            raise ValueError("FP16 is a TensorRT engine configuration; ONNX Runtime uses the source FP32 graph")
        if session is None:
            import onnxruntime as ort
            session = ort.InferenceSession(str(model_path(model, precision)),
                                           providers=["CPUExecutionProvider"])
        started = perf_counter()
        logits = np.asarray(session.run(None, {session.get_inputs()[0].name: x})[0])
        latency_ms = (perf_counter() - started) * 1000
    elif backend == "TensorRT":
        engine_path = HERE / "device_output" / "engines" / f"{model}_{precision}.plan"
        if not engine_path.is_file():
            raise FileNotFoundError(f"Engine belum dibuat di perangkat: {engine_path.name}")
        from deployment import verify_engine
        precision_evidence = verify_engine(engine_path, model, precision, model_path(model, precision))
        from tensorrt_runner import TensorRTEngineRunner
        logits, latency_ms = TensorRTEngineRunner(engine_path).run(x)
        logits = np.asarray(logits).reshape(1, 6)
    else:
        raise ValueError("Backend tidak dikenal")
    if logits.shape != (1, 6) or not np.isfinite(logits).all():
        raise RuntimeError("Output model bukan enam logit finite")
    scores = _softmax(logits[0])
    index = int(np.argmax(scores))
    return {
        "model": model, "precision": precision, "backend": backend,
        "source_graph": precision if backend == "ONNX Runtime CPU" else None,
        "actual_precision_evidence": precision_evidence if backend == "TensorRT" else "ONNX source graph; engine precision not applicable",
        "class_code": CLASSES[index], "display_label": DISPLAY[index],
        "top_score": float(scores[index]), "scores": scores.tolist(),
        "logits": logits[0].tolist(), "model_forward_ms": float(latency_ms),
    }
