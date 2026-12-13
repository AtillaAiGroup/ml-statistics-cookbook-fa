"""تصحیح آزمون‌های چندگانه — Multiple-testing correction.

FA: بونفرونی و هولم (FWER) و بنجامینی–هوخ‌برگ (FDR).
EN: Bonferroni and Holm adjusted p-values (FWER control) and
Benjamini-Hochberg q-values (FDR control), returned in input order.
"""

from __future__ import annotations

import random
from typing import Sequence

__all__ = ["bonferroni", "holm", "benjamini_hochberg", "demo"]


def _check(p_values: Sequence[float]) -> list[float]:
    ps = [float(p) for p in p_values]
    if any(not 0.0 <= p <= 1.0 for p in ps):
        raise ValueError("p-values must be in [0, 1]")
    return ps


def bonferroni(p_values: Sequence[float]) -> list[float]:
    """Adjusted p_i = min(1, m * p_i). Simple, conservative."""
    ps = _check(p_values)
    return [min(1.0, len(ps) * p) for p in ps]


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values; uniformly beats Bonferroni."""
    ps = _check(p_values)
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, (m - rank) * ps[idx])
        adjusted[idx] = min(1.0, running_max)
    return adjusted


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """BH q-values: smallest FDR level at which each hypothesis is rejected."""
    ps = _check(p_values)
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adjusted = [0.0] * m
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        running_min = min(running_min, ps[idx] * m / (rank + 1))
        adjusted[idx] = min(1.0, running_min)
    return adjusted


def demo(seed: int = 42) -> dict:
    """Seeded demo: 20 null tests (uniform p) + 3 real signals."""
    rng = random.Random(seed)
    p_values = [round(rng.random(), 4) for _ in range(20)] + [0.0004, 0.003, 0.02]
    def count(adj: list[float]) -> int:
        return sum(1 for p in adj if p < 0.05)
    return {"data": "SYNTHETIC 20 null p~U(0,1) + 3 signals, seed=42",
            "n_tests": len(p_values),
            "rejections_at_0.05": {
                "uncorrected": count(p_values),
                "bonferroni": count(bonferroni(p_values)),
                "holm": count(holm(p_values)),
                "bh_fdr": count(benjamini_hochberg(p_values))},
            "signal_p_values": [0.0004, 0.003, 0.02],
            "signal_holm_adjusted": [round(v, 4) for v in holm(p_values)[-3:]],
            "signal_bh_q": [round(v, 4) for v in benjamini_hochberg(p_values)[-3:]]}
