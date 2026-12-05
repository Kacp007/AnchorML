"""
Descriptive statistics shared by every benchmark report.

Percentiles use linear interpolation between closest ranks (Hyndman & Fan
type 7; numpy's default and ``statistics.quantiles(method="inclusive")``),
so "P95" means the same thing in the UI benchmark, the training matrix and
the transaction matrix.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, Iterable, List, Optional, Sequence


def clean(values: Iterable[Any]) -> List[float]:
    """Finite floats from *values*; ``None`` and ``""`` are skipped."""
    out = []
    for v in values:
        if v is None or v == "":
            continue
        f = float(v)
        if math.isfinite(f):
            out.append(f)
    return out


def percentile(values: Sequence[Any], p: float) -> Optional[float]:
    data = sorted(clean(values))
    if not data:
        return None
    k = (len(data) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return data[lo] + (data[hi] - data[lo]) * (k - lo)


def summarize(values: Iterable[Any]) -> Dict[str, Optional[float]]:
    """n, mean, sample SD, median, P95, P99, min and max."""
    data = clean(values)
    if not data:
        return {"n": 0, "mean": None, "sd": None, "median": None, "p95": None,
                "p99": None, "min": None, "max": None}
    return {
        "n": len(data),
        "mean": statistics.mean(data),
        "sd": statistics.stdev(data) if len(data) > 1 else 0.0,
        "median": statistics.median(data),
        "p95": percentile(data, 95),
        "p99": percentile(data, 99),
        "min": min(data),
        "max": max(data),
    }


def format_pm(mean: Optional[float], sd: Optional[float], digits: int) -> str:
    if mean is None:
        return ""
    return f"{mean:.{digits}f} ± {(sd or 0.0):.{digits}f}"
