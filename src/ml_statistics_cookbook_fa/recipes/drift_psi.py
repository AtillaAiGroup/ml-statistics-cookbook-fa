"""تشخیص رانش با PSI — Drift detection with PSI.

FA: شاخص پایداری جمعیت بین توزیع مرجع و جاری.
EN: Population Stability Index between reference and current
distributions: PSI = sum_b (cur% - ref%) * ln(cur% / ref%), bins from
reference quantiles. Convention: <0.1 stable, 0.1-0.25 watch, >0.25 drift.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

from .._common import quantile

__all__ = ["population_stability_index", "psi_verdict", "demo"]


def population_stability_index(reference: Sequence[float], current: Sequence[float],
                               *, n_bins: int = 10, epsilon: float = 1e-4) -> float:
    """PSI of ``current`` against ``reference`` (quantile bins from reference)."""
    ref = sorted(float(v) for v in reference)
    cur = [float(v) for v in current]
    if len(ref) < n_bins or not cur:
        raise ValueError("reference too small or current empty")
    edges = sorted({quantile(ref, i / n_bins) for i in range(1, n_bins)})
    def proportions(values: Sequence[float]) -> list[float]:
        counts = [0] * (len(edges) + 1)
        for v in values:
            b = 0
            while b < len(edges) and v > edges[b]:
                b += 1
            counts[b] += 1
        return [max(c / len(values), epsilon) for c in counts]
    ref_p, cur_p = proportions(ref), proportions(cur)
    return sum((c - r) * math.log(c / r) for r, c in zip(ref_p, cur_p))


def psi_verdict(psi: float) -> str:
    """Conventional traffic light (a convention, not a statistical law)."""
    if psi < 0.1:
        return "stable / پایدار"
    if psi < 0.25:
        return "watch / زیر نظر"
    return "drift / رانش جدی"


def demo(seed: int = 42) -> dict:
    """Seeded demo: reference N(0,1) vs stable, shifted, and widened windows."""
    rng = random.Random(seed)
    reference = [rng.gauss(0, 1) for _ in range(5000)]
    windows = {
        "stable_same_distribution": [rng.gauss(0, 1) for _ in range(5000)],
        "mean_shift_+0.5sd": [rng.gauss(0.5, 1) for _ in range(5000)],
        "mean_shift_+1.0sd": [rng.gauss(1.0, 1) for _ in range(5000)],
        "variance_x2": [rng.gauss(0, math.sqrt(2)) for _ in range(5000)],
    }
    return {"data": "SYNTHETIC reference N(0,1) n=5000, seed=42",
            "psi": {name: {"psi": round(population_stability_index(reference, w), 4),
                           "verdict": psi_verdict(population_stability_index(reference, w))}
                    for name, w in windows.items()}}
