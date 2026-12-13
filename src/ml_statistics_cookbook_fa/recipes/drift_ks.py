"""تشخیص رانش با KS — Drift detection with the KS test.

FA: بیشترین فاصلهٔ دو توزیع تجربی (D) و مقدار p آن.
EN: Two-sample Kolmogorov-Smirnov: D = sup|F_a - F_b|, p from the
Kolmogorov distribution series with the standard finite-n correction.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

__all__ = ["ks_2sample", "demo"]


def ks_2sample(a: Sequence[float], b: Sequence[float]) -> dict:
    """Two-sample KS test. Returns D (effect size) and two-sided p."""
    xs, ys = sorted(map(float, a)), sorted(map(float, b))
    if not xs or not ys:
        raise ValueError("both samples must be non-empty")
    i = j = 0
    d = 0.0
    while i < len(xs) and j < len(ys):
        v = min(xs[i], ys[j])
        while i < len(xs) and xs[i] <= v:
            i += 1
        while j < len(ys) and ys[j] <= v:
            j += 1
        d = max(d, abs(i / len(xs) - j / len(ys)))
    if d == 0.0:
        return {"D": 0.0, "p_value": 1.0}
    n_eff = len(xs) * len(ys) / (len(xs) + len(ys))
    lam = (math.sqrt(n_eff) + 0.12 + 0.11 / math.sqrt(n_eff)) * d
    # Kolmogorov survival function: 2 * sum_k (-1)^(k-1) exp(-2 k^2 lam^2)
    p = 2.0 * sum(((-1) ** (k - 1)) * math.exp(-2 * k * k * lam * lam)
                  for k in range(1, 101))
    return {"D": d, "p_value": min(1.0, max(0.0, p))}


def demo(seed: int = 42) -> dict:
    """Seeded demo: reference vs stable and shifted production windows."""
    rng = random.Random(seed)
    reference = [rng.gauss(0, 1) for _ in range(1000)]
    stable = [rng.gauss(0, 1) for _ in range(1000)]
    shifted = [rng.gauss(0.4, 1) for _ in range(1000)]
    def fmt(res: dict) -> dict:
        return {"D": round(res["D"], 4), "p_value": round(res["p_value"], 6)}
    return {"data": "SYNTHETIC reference N(0,1) n=1000, seed=42",
            "stable_window": fmt(ks_2sample(reference, stable)),
            "shifted_+0.4sd_window": fmt(ks_2sample(reference, shifted)),
            "note_fa": "D اندازهٔ رانش است؛ p فقط معناداری را می‌گوید."}
