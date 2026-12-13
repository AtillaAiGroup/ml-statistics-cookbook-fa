"""توان و حجم نمونهٔ A/B — A/B power & sample size.

FA: حجم نمونهٔ هر بازو، توان، و MDE برای مقایسهٔ دو نرخ تبدیل.
EN: Per-arm sample size, power, and MDE for two proportions
(normal approximation, pooled variance under H0).
"""

from __future__ import annotations

import math

from .._common import norm_cdf, norm_ppf

__all__ = ["sample_size_two_proportions", "power_two_proportions", "mde_two_proportions", "demo"]


def _check(p: float, name: str) -> None:
    if not 0.0 < p < 1.0:
        raise ValueError(f"{name} must be in (0, 1)")


def sample_size_two_proportions(p1: float, p2: float, *, alpha: float = 0.05,
                                power: float = 0.80) -> int:
    """Per-arm n to detect p1 -> p2 (two-sided alpha, given power)."""
    _check(p1, "p1"); _check(p2, "p2")
    if p1 == p2:
        raise ValueError("p1 and p2 must differ")
    pbar = (p1 + p2) / 2
    z_a, z_b = norm_ppf(1 - alpha / 2), norm_ppf(power)
    num = (z_a * math.sqrt(2 * pbar * (1 - pbar))
           + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / (p2 - p1) ** 2)


def power_two_proportions(p1: float, p2: float, n_per_arm: int, *,
                          alpha: float = 0.05) -> float:
    """Power at a fixed per-arm n (inverse of the sample-size formula)."""
    _check(p1, "p1"); _check(p2, "p2")
    pbar = (p1 + p2) / 2
    z_a = norm_ppf(1 - alpha / 2)
    num = abs(p2 - p1) * math.sqrt(n_per_arm) - z_a * math.sqrt(2 * pbar * (1 - pbar))
    den = math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return norm_cdf(num / den)


def mde_two_proportions(p1: float, n_per_arm: int, *, alpha: float = 0.05,
                        power: float = 0.80) -> float:
    """Smallest detectable absolute lift over baseline p1 at this n (bisection)."""
    _check(p1, "p1")
    lo, hi = 1e-9, min(0.999 - p1, 0.5)
    for _ in range(80):
        mid = (lo + hi) / 2
        if power_two_proportions(p1, p1 + mid, n_per_arm, alpha=alpha) < power:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def demo(seed: int = 42) -> dict:
    """Deterministic demo: baseline conversion 10%, target lift +2pp."""
    n = sample_size_two_proportions(0.10, 0.12)
    return {"baseline": 0.10, "target": 0.12, "alpha": 0.05, "power_target": 0.80,
            "n_per_arm": n, "n_total": 2 * n,
            "power_at_n_2000_per_arm": round(power_two_proportions(0.10, 0.12, 2000), 4),
            "mde_at_n_2000_per_arm_pp": round(100 * mde_two_proportions(0.10, 2000), 3),
            "note_fa": "اثر کوچک‌تر، نمونهٔ بسیار بزرگ‌تر می‌خواهد (مربع معکوس)."}
