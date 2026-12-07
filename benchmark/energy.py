"""Unit-explicit energy integration for timestamped Jetson power samples."""

from __future__ import annotations

import math


ENERGY_NOT_RELIABLY_MEASURABLE = "ENERGY_NOT_RELIABLY_MEASURABLE"
POWER_RAIL_NOT_VERIFIED = "POWER_RAIL_NOT_VERIFIED"


def trapezoidal_integral(times_s: list[float], values: list[float]) -> float:
    if len(times_s) != len(values) or len(times_s) < 2:
        raise ValueError("at least two aligned time/power samples are required")
    area = 0.0
    for index in range(len(times_s) - 1):
        left_t, right_t = float(times_s[index]), float(times_s[index + 1])
        left_v, right_v = float(values[index]), float(values[index + 1])
        if not all(math.isfinite(value) for value in (left_t, right_t, left_v, right_v)):
            raise ValueError("nonfinite timestamp or power value")
        delta = right_t - left_t
        if delta <= 0:
            raise ValueError("timestamps must be strictly increasing")
        if left_v < 0 or right_v < 0:
            # Incremental series may be signed and uses its own integrator flag below.
            raise ValueError("gross rail power must be nonnegative")
        area += delta * (left_v + right_v) / 2.0
    return area


def _interval_summary(times: list[float]) -> dict:
    if len(times) < 2:
        return {"status": "INSUFFICIENT_SAMPLES", "effective_frequency_hz": None,
                "median_interval_s": None, "max_interval_s": None,
                "sampled_duration_s": None}
    intervals = [right - left for left, right in zip(times, times[1:])]
    if any(not math.isfinite(value) or value <= 0 for value in intervals):
        return {"status": "INVALID_TIMESTAMPS", "effective_frequency_hz": None,
                "median_interval_s": None, "max_interval_s": None,
                "sampled_duration_s": None}
    duration = times[-1] - times[0]
    ordered = sorted(intervals)
    median = ordered[len(ordered) // 2]
    return {"status": "PASS", "effective_frequency_hz": (len(times) - 1) / duration,
            "median_interval_s": median, "max_interval_s": max(intervals),
            "sampled_duration_s": duration}


def _series(capture: dict, rail: str) -> dict:
    records = capture.get("records") or []
    times = []
    powers = []
    missing_rail = 0
    malformed = 0
    for record in records:
        timestamp = record.get("timestamp_monotonic_s")
        rail_reading = (record.get("rails") or {}).get(rail)
        if record.get("line_status") != "PASS" or record.get("invalid_rails"):
            malformed += 1
        if rail_reading is None:
            missing_rail += 1
            continue
        try:
            power = float(rail_reading["instantaneous_power_w"])
            timestamp = float(timestamp)
        except (KeyError, TypeError, ValueError):
            malformed += 1
            continue
        if not math.isfinite(timestamp) or not math.isfinite(power) or power < 0:
            malformed += 1
            continue
        times.append(timestamp)
        powers.append(power)
    return {"times_s": times, "power_w": powers, "record_count": len(records),
            "missing_rail_count": missing_rail, "malformed_count": malformed,
            "sampling": _interval_summary(times)}


def _signed_trapezoid(times: list[float], values: list[float]) -> float:
    if len(times) != len(values) or len(times) < 2:
        raise ValueError("at least two aligned samples are required")
    total = 0.0
    for index in range(len(times) - 1):
        left_t, right_t = float(times[index]), float(times[index + 1])
        left_v, right_v = float(values[index]), float(values[index + 1])
        if not all(math.isfinite(value) for value in (left_t, right_t, left_v, right_v)):
            raise ValueError("nonfinite timestamp or power value")
        delta = right_t - left_t
        if delta <= 0:
            raise ValueError("timestamps must be strictly increasing")
        total += delta * (left_v + right_v) / 2.0
    return total


def _power_summary(values: list[float]) -> dict:
    ordered = sorted(float(value) for value in values)

    def percentile(percent: float) -> float:
        position = (len(ordered) - 1) * percent / 100.0
        lower, upper = math.floor(position), math.ceil(position)
        if lower == upper:
            return ordered[lower]
        fraction = position - lower
        return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction

    return {"sample_count": len(ordered), "unit": "W",
            "mean": sum(ordered) / len(ordered), "p50": percentile(50),
            "p95": percentile(95), "maximum": ordered[-1]}


def inference_count_in_sampled_span(capture: dict, completion_times_s: list[float],
                                   rail: str) -> dict:
    """Count active inference completions inside the valid rail sample interval."""
    sample_times = []
    for record in capture.get("records") or []:
        if record.get("line_status") != "PASS" or record.get("invalid_rails"):
            continue
        if rail not in (record.get("rails") or {}):
            continue
        timestamp = record.get("timestamp_monotonic_s")
        if isinstance(timestamp, (int, float)) and math.isfinite(float(timestamp)):
            sample_times.append(float(timestamp))
    if len(sample_times) < 2:
        return {"sample_count": len(sample_times), "sampled_start_monotonic_s": None,
                "sampled_end_monotonic_s": None, "inference_count": 0}
    sampled_start, sampled_end = sample_times[0], sample_times[-1]
    count = sum(1 for value in completion_times_s
                if math.isfinite(float(value)) and sampled_start <= float(value) <= sampled_end)
    return {"sample_count": len(sample_times), "sampled_start_monotonic_s": sampled_start,
            "sampled_end_monotonic_s": sampled_end, "inference_count": count}


def _capture_problem(series: dict, capture: dict, minimum_samples: int,
                     minimum_hz: float) -> str | None:
    if series["record_count"] == 0:
        return "NO_TELEMETRY_SAMPLES"
    if series["missing_rail_count"] == series["record_count"]:
        return POWER_RAIL_NOT_VERIFIED
    if series["sampling"]["status"] == "INVALID_TIMESTAMPS":
        return "DUPLICATE_OR_NONMONOTONIC_TIMESTAMPS"
    if series["malformed_count"] or series["missing_rail_count"]:
        return "MALFORMED_OR_MISSING_POWER_RAIL_SAMPLE"
    if len(series["times_s"]) < minimum_samples:
        return "INSUFFICIENT_TELEMETRY_SAMPLE_COUNT"
    sampling = series["sampling"]
    if sampling["status"] != "PASS" or sampling["effective_frequency_hz"] < minimum_hz:
        return "TELEMETRY_RESOLUTION_TOO_LOW"
    max_gap = sampling["max_interval_s"]
    gap_limit = max(2.5 * sampling["median_interval_s"], 2.0 / minimum_hz)
    if max_gap > gap_limit:
        return "TELEMETRY_GAP_TOO_LARGE"
    window_start = capture.get("window_start_monotonic_s")
    window_end = capture.get("window_end_monotonic_s")
    if (not isinstance(window_start, (int, float)) or not isinstance(window_end, (int, float))
            or not math.isfinite(float(window_start)) or not math.isfinite(float(window_end))
            or float(window_end) <= float(window_start)):
        return "MEASUREMENT_WINDOW_BOUNDARIES_MISSING_OR_INVALID"
    window_start, window_end = float(window_start), float(window_end)
    first_sample, last_sample = series["times_s"][0], series["times_s"][-1]
    if first_sample < window_start or last_sample > window_end:
        return "TELEMETRY_SAMPLE_OUTSIDE_MEASUREMENT_WINDOW"
    start_edge_gap = first_sample - window_start
    end_edge_gap = window_end - last_sample
    sampling.update({"measurement_window_duration_s": window_end - window_start,
                     "start_edge_gap_s": start_edge_gap,
                     "end_edge_gap_s": end_edge_gap,
                     "sampled_coverage_fraction": (last_sample - first_sample) /
                     (window_end - window_start)})
    if start_edge_gap > gap_limit or end_edge_gap > gap_limit:
        return "TELEMETRY_WINDOW_COVERAGE_INCOMPLETE"
    return None


def calculate_energy(
    idle_capture: dict,
    active_capture: dict,
    rail: str,
    inference_count: int,
    power_rail_scope: str | None,
    minimum_samples: int = 5,
    minimum_effective_hz: float = 0.5,
) -> dict:
    """Calculate module/rail gross and idle-subtracted energy; preserve signed deltas."""
    result = {
        "POWER_STATUS": POWER_RAIL_NOT_VERIFIED,
        "ENERGY_STATUS": ENERGY_NOT_RELIABLY_MEASURABLE,
        "power_rail": rail,
        "power_rail_scope": power_rail_scope,
        "power_unit": "W",
        "energy_unit": "J",
        "energy_per_inference_unit": "J/inference",
        "integration_method": "trapezoidal_rule_over_instantaneous_power_and_monotonic_timestamps",
        "power_source": "tegrastats",
        "power_sample_kind": "instantaneous; average rail values are retained but not integrated",
        "idle_power_statistics_w": None,
        "active_power_statistics_w": None,
        "sensor_uncertainty_and_resolution_note": (
            "Sensor accuracy/quantization uncertainty is not characterized in host-only Stage 4A; "
            "observed sample cadence, interval, count, and maximum gap are reported, with a minimum "
            "0.5 Hz and maximum-gap acceptance guard. This is not a formal uncertainty interval."
        ),
        "sampling_acceptance_policy": {"minimum_samples_per_phase": minimum_samples,
                                       "minimum_effective_frequency_hz": minimum_effective_hz,
                                       "maximum_gap_rule": "max(2.5 * median_interval, 2 / minimum_effective_frequency)"},
        "inference_count": inference_count if isinstance(inference_count, int) and inference_count > 0 else None,
        "gross_energy_j": None,
        "gross_energy_per_inference_j": None,
        "idle_energy_j": None,
        "idle_average_power_w": None,
        "incremental_energy_j": None,
        "incremental_energy_per_inference_j": None,
        "incremental_energy_status": ENERGY_NOT_RELIABLY_MEASURABLE,
        "idle_sampling": None,
        "active_sampling": None,
        "error_reason": None,
    }
    if not rail or not power_rail_scope:
        result["error_reason"] = "POWER_RAIL_NAME_OR_SCOPE_NOT_VERIFIED"
        return result
    if not isinstance(inference_count, int) or inference_count <= 0:
        result["error_reason"] = "INFERENCE_COUNT_MISSING_OR_INVALID"
        return result
    idle = _series(idle_capture, rail)
    active = _series(active_capture, rail)
    result["idle_sampling"] = idle["sampling"]
    result["active_sampling"] = active["sampling"]
    idle_problem = _capture_problem(idle, idle_capture, minimum_samples, minimum_effective_hz)
    active_problem = _capture_problem(active, active_capture, minimum_samples, minimum_effective_hz)
    if idle_problem or active_problem:
        result["error_reason"] = {"idle": idle_problem, "active": active_problem}
        if POWER_RAIL_NOT_VERIFIED in str(result["error_reason"]):
            result["POWER_STATUS"] = POWER_RAIL_NOT_VERIFIED
        elif ("MISSING_POWER_RAIL" in str(result["error_reason"])
              or "COVERAGE_INCOMPLETE" in str(result["error_reason"])):
            result["POWER_STATUS"] = "POWER_SAMPLE_INCOMPLETE"
        elif "NO_TELEMETRY_SAMPLES" in str(result["error_reason"]):
            result["POWER_STATUS"] = "POWER_RAIL_NOT_VERIFIED"
        else:
            result["POWER_STATUS"] = "POWER_SAMPLE_INSUFFICIENT"
        return result

    try:
        idle_energy_j = trapezoidal_integral(idle["times_s"], idle["power_w"])
        active_energy_j = trapezoidal_integral(active["times_s"], active["power_w"])
        idle_duration = idle["times_s"][-1] - idle["times_s"][0]
        active_duration = active["times_s"][-1] - active["times_s"][0]
        if idle_duration <= 0 or active_duration <= 0:
            raise ValueError("sampled measurement window has no positive duration")
        idle_average_w = idle_energy_j / idle_duration
        incremental_values = [power - idle_average_w for power in active["power_w"]]
        incremental_energy_j = _signed_trapezoid(active["times_s"], incremental_values)
    except (ValueError, OverflowError) as exc:
        result["POWER_STATUS"] = "POWER_SAMPLE_INVALID"
        result["error_reason"] = f"{type(exc).__name__}: {exc}"
        return result

    result.update({
        "POWER_STATUS": "PASS",
        "idle_power_statistics_w": _power_summary(idle["power_w"]),
        "active_power_statistics_w": _power_summary(active["power_w"]),
        "gross_energy_j": active_energy_j,
        "gross_energy_per_inference_j": active_energy_j / inference_count,
        "idle_energy_j": idle_energy_j,
        "idle_average_power_w": idle_average_w,
        "idle_window_start_monotonic_s": idle["times_s"][0],
        "idle_window_end_monotonic_s": idle["times_s"][-1],
        "active_window_start_monotonic_s": active["times_s"][0],
        "active_window_end_monotonic_s": active["times_s"][-1],
        "active_sampled_duration_s": active_duration,
        "incremental_energy_j": incremental_energy_j,
        "incremental_energy_per_inference_j": incremental_energy_j / inference_count,
        "ENERGY_STATUS": "PASS" if incremental_energy_j >= 0 else ENERGY_NOT_RELIABLY_MEASURABLE,
        "incremental_energy_status": "PASS" if incremental_energy_j >= 0 else "NEGATIVE_INCREMENTAL_DIAGNOSTIC",
        "error_reason": None if incremental_energy_j >= 0 else
        "incremental energy is negative; retained without clipping and marked unreliable",
    })
    return result
