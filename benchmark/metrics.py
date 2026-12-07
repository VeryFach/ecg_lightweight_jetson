"""Pure latency-summary functions shared by tests and the physical runner."""

from __future__ import annotations

import math
import statistics


def summarize_latency_ms(values_ms: list[float]) -> dict:
    if not values_ms:
        return {"status": "NOT RUN", "sample_count": 0, "unit": "ms",
                "p50": None, "p95": None, "p99": None, "mean": None,
                "standard_deviation": None, "throughput_inferences_per_second": None}
    values = [float(value) for value in values_ms]
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("latency samples must be finite and nonnegative")
    ordered = sorted(values)

    def percentile(percent: float) -> float:
        index = (len(ordered) - 1) * percent / 100.0
        lower = math.floor(index)
        upper = math.ceil(index)
        if lower == upper:
            return ordered[lower]
        fraction = index - lower
        return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction

    mean = statistics.fmean(values)
    return {"status": "PASS", "sample_count": len(values), "unit": "ms",
            "p50": percentile(50), "p95": percentile(95), "p99": percentile(99),
            "mean": mean,
            "standard_deviation": statistics.stdev(values) if len(values) >= 2 else None,
            "throughput_inferences_per_second": 1000.0 / mean if mean > 0 else None}
