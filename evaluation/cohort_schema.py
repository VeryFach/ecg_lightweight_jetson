"""Cohort-manifest parsing and model-input validation for Stage 4C."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np


CLASSES = ("SR", "ST", "SB", "SVTA", "AFIB", "AFL")
REQUIRED_FIELDS = (
    "record_uid", "source_dataset", "fold", "label_index", "label_name",
    "input_tensor_reference", "input_sha256", "preprocessing_version",
    "normalization_hash", "split_provenance",
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SCHEMA_NAME = "stage_04c_cohort_manifest_v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preprocessing_bundle_version(deployment_root: Path) -> str:
    """Stable identifier for the frozen transform/config/normalization bundle."""
    digest = hashlib.sha256()
    for relative in ("frozen/preprocessing.py", "frozen/preprocessing_config.json",
                     "normalization_stats.json"):
        path = deployment_root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Frozen preprocessing dependency is missing: {relative}")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return f"frozen-stft-12lead-sha256:{digest.hexdigest()}"


def _nonempty_text(value: Any, field: str, row_number: int) -> str:
    if value is None or isinstance(value, (dict, list)):
        raise ValueError(f"Row {row_number}: {field} must be non-empty text")
    text = str(value).strip()
    if not text:
        raise ValueError(f"Row {row_number}: {field} must be non-empty text")
    return text


def _load_raw_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                raise ValueError("Cohort CSV has no header")
            missing = sorted(set(REQUIRED_FIELDS) - set(reader.fieldnames))
            if missing:
                raise ValueError(f"Cohort CSV is missing fields: {missing}")
            return list(reader)
    if suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or value.get("schema") != SCHEMA_NAME:
            raise ValueError(f"Cohort JSON must use schema {SCHEMA_NAME}")
        rows = value.get("records")
        if not isinstance(rows, list):
            raise ValueError("Cohort JSON 'records' must be a list")
        return rows
    raise ValueError("Cohort manifest must be JSON or CSV")


def load_cohort_manifest(path: Path) -> list[dict[str, Any]]:
    """Validate metadata only; this function never opens referenced tensors."""
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Cohort manifest is missing: {path}")
    raw_rows = _load_raw_rows(path)
    if not raw_rows:
        raise ValueError("Cohort manifest must contain at least one UID")

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    folds: set[str] = set()
    for position, raw in enumerate(raw_rows, start=2):
        if not isinstance(raw, dict):
            raise ValueError(f"Row {position}: cohort record must be an object")
        missing = sorted(set(REQUIRED_FIELDS) - set(raw))
        if missing:
            raise ValueError(f"Row {position}: missing fields: {missing}")
        uid = _nonempty_text(raw.get("record_uid"), "record_uid", position)
        if uid in seen:
            raise ValueError(f"Duplicate record_uid in cohort manifest: {uid}")
        seen.add(uid)
        source = _nonempty_text(raw.get("source_dataset"), "source_dataset", position).upper()
        if source not in ("PTBXL", "ZHENG"):
            raise ValueError(f"Row {position}: source_dataset must be PTBXL or ZHENG")
        fold = _nonempty_text(raw.get("fold"), "fold", position)
        folds.add(fold)
        try:
            label_index = int(raw.get("label_index"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Row {position}: label_index must be an integer") from exc
        if not 0 <= label_index < len(CLASSES):
            raise ValueError(f"Row {position}: label_index must be in [0, 5]")
        label_name = _nonempty_text(raw.get("label_name"), "label_name", position)
        if label_name != CLASSES[label_index]:
            raise ValueError(f"Row {position}: label_name does not match the frozen class order")
        tensor_ref = _nonempty_text(raw.get("input_tensor_reference"), "input_tensor_reference", position)
        input_hash = _nonempty_text(raw.get("input_sha256"), "input_sha256", position).lower()
        normalization_hash = _nonempty_text(raw.get("normalization_hash"), "normalization_hash", position).lower()
        if not SHA256_RE.fullmatch(input_hash) or not SHA256_RE.fullmatch(normalization_hash):
            raise ValueError(f"Row {position}: input_sha256 and normalization_hash must be lowercase SHA-256")
        preprocessing_version = _nonempty_text(raw.get("preprocessing_version"), "preprocessing_version", position)
        provenance = raw.get("split_provenance")
        if isinstance(provenance, (dict, list)):
            provenance = json.dumps(provenance, sort_keys=True, ensure_ascii=False)
        provenance = _nonempty_text(provenance, "split_provenance", position)
        patient_group = raw.get("patient_group")
        if patient_group is not None and str(patient_group).strip():
            patient_group = _nonempty_text(patient_group, "patient_group", position)
        else:
            patient_group = None
        records.append({
            "record_uid": uid,
            "source_dataset": source,
            "fold": fold,
            "label_index": label_index,
            "label_name": label_name,
            "input_tensor_reference": tensor_ref,
            "input_sha256": input_hash,
            "preprocessing_version": preprocessing_version,
            "normalization_hash": normalization_hash,
            "split_provenance": provenance,
            "patient_group": patient_group,
        })
    if len(folds) != 1:
        raise ValueError(f"One evaluation cohort must have exactly one fold; found {sorted(folds)}")
    return records


def resolve_tensor_path(record: dict[str, Any], manifest_path: Path,
                        cohort_root: Path | None = None) -> Path:
    base = cohort_root.resolve() if cohort_root else manifest_path.resolve().parent
    reference = Path(record["input_tensor_reference"])
    resolved = reference.resolve() if reference.is_absolute() else (base / reference).resolve()
    try:
        resolved.relative_to(base)
    except ValueError as exc:
        raise ValueError("Tensor reference escapes the approved cohort root") from exc
    return resolved


def load_validated_tensor(path: Path, expected_sha256: str) -> np.ndarray:
    """Read one tensor after safety gates; enforce hash, dtype, shape and finiteness."""
    if not path.is_file():
        raise FileNotFoundError(f"Input tensor is missing: {path}")
    actual_hash = sha256_file(path)
    if actual_hash != expected_sha256:
        raise ValueError(f"Input tensor checksum mismatch: {path}")
    tensor = np.load(path, allow_pickle=False)
    if tensor.dtype != np.float32:
        raise ValueError(f"Expected float32 tensor, found {tensor.dtype}: {path}")
    if tensor.shape == (1, 12, 64, 64):
        tensor = tensor[0]
    if tensor.shape != (12, 64, 64):
        raise ValueError(f"Expected [12,64,64] or [1,12,64,64], found {tensor.shape}: {path}")
    if not np.isfinite(tensor).all():
        raise ValueError(f"Input tensor contains NaN or Inf: {path}")
    return np.ascontiguousarray(tensor)
