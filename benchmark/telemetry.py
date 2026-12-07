"""Read and parse tegrastats power samples without changing Jetson settings."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone


RAIL_RE = re.compile(r"\b(?P<rail>VDD[A-Z0-9_]*)\s+(?P<reading>[^\s]+)")
PAIR_RE = re.compile(
    r"^(?P<instant>[+-]?(?:\d+(?:\.\d*)?|\.\d+))(?P<instant_unit>[A-Za-z]*)/"
    r"(?P<average>[+-]?(?:\d+(?:\.\d*)?|\.\d+))(?P<average_unit>[A-Za-z]*)$"
)
TEMP_RE = re.compile(r"\b(?P<sensor>[A-Z0-9_]+)@(?P<celsius>[+-]?(?:\d+(?:\.\d*)?|\.\d+))C\b")


def _power_w(value_text: str, unit_text: str, default_unit: str) -> tuple[float, str]:
    unit = unit_text or default_unit
    normalized = unit.lower()
    value = float(value_text)
    if not math.isfinite(value) or value < 0:
        raise ValueError("power must be finite and nonnegative")
    if normalized == "mw":
        return value / 1000.0, "mW" if unit_text else f"implicit {default_unit}"
    if normalized == "w":
        return value, "W" if unit_text else f"implicit {default_unit}"
    raise ValueError(f"unrecognized power unit: {unit}")


def parse_tegrastats_line(
    raw_line: str,
    timestamp_monotonic_s: float,
    timestamp_wallclock_utc: str,
    requested_rail: str | None = None,
    default_unit: str = "mW",
) -> dict:
    """Parse all VDD rail pairs; NVIDIA tegrastats rail values are documented in mW."""
    if default_unit not in ("mW", "W"):
        raise ValueError("default_unit must be explicitly set to mW or W")
    result = {
        "raw_line": raw_line.rstrip("\r\n"),
        "timestamp_monotonic_s": timestamp_monotonic_s,
        "timestamp_wallclock_utc": timestamp_wallclock_utc,
        "timestamp_monotonic_unit": "s",
        "rails": {},
        "invalid_rails": [],
        "source": "tegrastats",
        "source_default_power_unit": default_unit,
        "line_status": "POWER_RAIL_NOT_VERIFIED",
    }
    if (not isinstance(timestamp_monotonic_s, (int, float))
            or not math.isfinite(float(timestamp_monotonic_s))):
        result["line_status"] = "MALFORMED"
        result["timestamp_error"] = "nonfinite_monotonic_timestamp"
        return result
    matches = list(RAIL_RE.finditer(result["raw_line"]))
    if not matches:
        result["line_status"] = "POWER_RAIL_NOT_VERIFIED"
        if requested_rail:
            result["requested_rail_status"] = "POWER_RAIL_NOT_VERIFIED"
        return result
    for match in matches:
        rail, reading = match.group("rail"), match.group("reading")
        if rail in result["rails"]:
            result["invalid_rails"].append({"rail": rail, "reading": reading,
                                            "reason": "duplicate_rail_name_in_sample"})
            continue
        pair = PAIR_RE.fullmatch(reading)
        if not pair:
            result["invalid_rails"].append({"rail": rail, "reading": reading,
                                            "reason": "malformed_power_pair"})
            continue
        try:
            instant_w, instant_unit = _power_w(pair.group("instant"), pair.group("instant_unit"), default_unit)
            average_w, average_unit = _power_w(pair.group("average"), pair.group("average_unit"), default_unit)
        except (ValueError, OverflowError) as exc:
            result["invalid_rails"].append({"rail": rail, "reading": reading,
                                            "reason": str(exc)})
            continue
        result["rails"][rail] = {
            "instantaneous_power_w": instant_w,
            "average_power_w": average_w,
            "instantaneous_source_unit": instant_unit,
            "average_source_unit": average_unit,
            "interpretation": "first value instantaneous, second value average, per tegrastats documentation",
        }
    result["line_status"] = "PASS" if result["rails"] and not result["invalid_rails"] else "MALFORMED"
    if requested_rail:
        result["requested_rail_status"] = "PASS" if requested_rail in result["rails"] else "POWER_RAIL_NOT_VERIFIED"
    return result


def summarize_sampling(records: list[dict]) -> dict:
    times = [float(item["timestamp_monotonic_s"]) for item in records
             if item.get("line_status") == "PASS" and isinstance(item.get("timestamp_monotonic_s"), (int, float))]
    if len(times) < 2:
        return {"status": "INSUFFICIENT_SAMPLES", "sample_count": len(times),
                "effective_frequency_hz": None, "median_interval_s": None,
                "max_interval_s": None}
    intervals = [right - left for left, right in zip(times, times[1:])]
    if any(not math.isfinite(value) or value <= 0 for value in intervals):
        return {"status": "INVALID_TIMESTAMPS", "sample_count": len(times),
                "effective_frequency_hz": None, "median_interval_s": None,
                "max_interval_s": None}
    duration = times[-1] - times[0]
    return {"status": "PASS", "sample_count": len(times),
            "effective_frequency_hz": (len(times) - 1) / duration if duration > 0 else None,
            "median_interval_s": sorted(intervals)[len(intervals) // 2],
            "max_interval_s": max(intervals),
            "first_monotonic_s": times[0], "last_monotonic_s": times[-1],
            "sampled_duration_s": duration}


def summarize_temperatures(records: list[dict]) -> dict:
    readings: dict[str, list[float]] = {}
    for record in records:
        for match in TEMP_RE.finditer(record.get("raw_line", "")):
            value = float(match.group("celsius"))
            if math.isfinite(value):
                readings.setdefault(match.group("sensor"), []).append(value)
    return {sensor: {"min_c": min(values), "max_c": max(values), "sample_count": len(values)}
            for sensor, values in readings.items()}


class TegrastatsSampler:
    """Capture timestamped tegrastats lines in a worker thread for one bounded window."""

    def __init__(self, interval_ms: int = 1000, executable: str | None = None,
                 requested_rail: str | None = None):
        if interval_ms < 1:
            raise ValueError("interval_ms must be positive")
        self.interval_ms = interval_ms
        self.executable = executable or shutil.which("tegrastats")
        self.requested_rail = requested_rail
        self.process: subprocess.Popen | None = None
        self.thread: threading.Thread | None = None
        self.stderr_thread: threading.Thread | None = None
        self.records: list[dict] = []
        self.stderr_chunks: list[str] = []
        self.error: str | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        if not self.executable:
            raise FileNotFoundError("tegrastats is not available")
        self.process = subprocess.Popen(
            [self.executable, "--interval", str(self.interval_ms)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
        )
        self.thread = threading.Thread(target=self._read_lines, name="tegrastats-reader", daemon=True)
        self.stderr_thread = threading.Thread(target=self._read_stderr, name="tegrastats-stderr", daemon=True)
        self.thread.start()
        self.stderr_thread.start()

    def _read_lines(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        try:
            for line in self.process.stdout:
                monotonic = time.monotonic()
                wallclock = datetime.now(timezone.utc).isoformat()
                record = parse_tegrastats_line(line, monotonic, wallclock,
                                               requested_rail=self.requested_rail)
                with self._lock:
                    self.records.append(record)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def _read_stderr(self) -> None:
        assert self.process is not None and self.process.stderr is not None
        try:
            for chunk in iter(lambda: self.process.stderr.read(1024), ""):
                self.stderr_chunks.append(chunk)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def stop(self) -> dict:
        if self.process is None:
            return {"records": [], "stderr": None, "error": "sampler_not_started"}
        process = self.process
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        if self.thread is not None:
            self.thread.join(timeout=5)
        if self.stderr_thread is not None:
            self.stderr_thread.join(timeout=5)
        with self._lock:
            records = list(self.records)
        stderr = "".join(self.stderr_chunks)
        return {"records": records, "stderr": stderr.strip() or None,
                "return_code": process.returncode, "reader_error": self.error,
                "interval_requested_ms": self.interval_ms,
                "sampling_summary": summarize_sampling(records)}
