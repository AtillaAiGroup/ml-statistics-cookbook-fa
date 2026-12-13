"""پیش‌بینی همدیس جداشده — Split conformal prediction.

FA: بازهٔ پوشش‌تضمینی برای هر مدل، با چندک اصلاح‌شدهٔ خطای کالیبراسیون.
EN: Guaranteed-coverage intervals for any model via the finite-sample
corrected quantile of calibration absolute residuals:
q = Quantile_{ceil((n+1)(1-alpha))/n}(|residuals|).
"""

from __future__ import annotations

import math
import random
from typing import Sequence

__all__ = ["conformal_quantile", "conformal_interval", "empirical_coverage", "demo"]


def conformal_quantile(cal_residuals: Sequence[float], alpha: float = 0.10) -> float:
    """Corrected (1-alpha) quantile of absolute calibration residuals."""
    res = sorted(abs(float(r)) for r in cal_residuals)
    if not res:
        raise ValueError("need calibration residuals")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    rank = math.ceil((len(res) + 1) * (1 - alpha))
    if rank > len(res):
        return math.inf  # alpha too small for this calibration size
    return res[max(rank, 1) - 1]


def conformal_interval(prediction: float, q: float) -> tuple[float, float]:
    """Symmetric interval prediction +/- q."""
    return (prediction - q, prediction + q)


def empirical_coverage(y_true: Sequence[float], predictions: Sequence[float],
                       q: float) -> float:
    """Fraction of true values inside prediction +/- q."""
    if len(y_true) != len(predictions) or not y_true:
        raise ValueError("length mismatch")
    inside = sum(1 for y, p in zip(y_true, predictions) if abs(y - p) <= q)
    return inside / len(y_true)


def demo(seed: int = 42) -> dict:
    """Seeded demo: y = 3x + noise; simple linear predictor, 90% intervals."""
    rng = random.Random(seed)
    def gen(n: int) -> list[tuple[float, float]]:
        return [(x := rng.uniform(0, 10), 3 * x + rng.gauss(0, 2.0)) for _ in range(n)]
    cal, test = gen(500), gen(2000)
    residuals = [y - 3 * x for x, y in cal]  # true slope known in this demo
    q = conformal_quantile(residuals, alpha=0.10)
    coverage = empirical_coverage([y for _, y in test], [3 * x for x, _ in test], q)
    return {"data": "SYNTHETIC y=3x+N(0,2), cal n=500, test n=2000, seed=42",
            "alpha": 0.10, "q": round(q, 4), "interval_half_width": round(q, 4),
            "empirical_coverage": round(coverage, 4),
            "note_fa": "پوشش تجربی باید نزدیک ۰٫۹۰ یا کمی بالاتر باشد."}
