"""اندازهٔ اثر — Effect sizes (Cohen d, Cliff delta).

FA: «چقدر» به‌جای فقط «هست یا نیست»: d کوهن و دلتای کلیف.
EN: 'How much', not just 'whether': Cohen's d (pooled SD), Hedges' g
(small-sample correction), and Cliff's delta (dominance probability).
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Sequence

__all__ = ["cohens_d", "hedges_g", "cliffs_delta", "demo"]


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """(mean_a - mean_b) / pooled SD."""
    xs, ys = list(map(float, a)), list(map(float, b))
    if len(xs) < 2 or len(ys) < 2:
        raise ValueError("need at least 2 per group")
    var_pooled = (((len(xs) - 1) * statistics.variance(xs)
                   + (len(ys) - 1) * statistics.variance(ys))
                  / (len(xs) + len(ys) - 2))
    if var_pooled == 0:
        raise ValueError("pooled variance is zero")
    return (statistics.fmean(xs) - statistics.fmean(ys)) / math.sqrt(var_pooled)


def hedges_g(a: Sequence[float], b: Sequence[float]) -> float:
    """Cohen's d with the small-sample bias correction factor J."""
    d = cohens_d(a, b)
    df = len(a) + len(b) - 2
    j = 1 - 3 / (4 * df - 1)
    return j * d


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """P(a > b) - P(a < b) over all pairs, in [-1, 1]. Robust, ordinal."""
    xs, ys = list(map(float, a)), list(map(float, b))
    if not xs or not ys:
        raise ValueError("both groups must be non-empty")
    greater = sum(1 for x in xs for y in ys if x > y)
    less = sum(1 for x in xs for y in ys if x < y)
    return (greater - less) / (len(xs) * len(ys))


def demo(seed: int = 42) -> dict:
    """Seeded demo: skewed synthetic outcome, treatment shifted up."""
    rng = random.Random(seed)
    control = [math.exp(rng.gauss(3.0, 0.5)) for _ in range(60)]
    treatment = [math.exp(rng.gauss(3.35, 0.5)) for _ in range(60)]
    return {"data": "SYNTHETIC log-normal n=60+60, seed=42",
            "mean_control": round(statistics.fmean(control), 2),
            "mean_treatment": round(statistics.fmean(treatment), 2),
            "cohens_d": round(cohens_d(treatment, control), 4),
            "hedges_g": round(hedges_g(treatment, control), 4),
            "cliffs_delta": round(cliffs_delta(treatment, control), 4),
            "note_fa": "دلتای کلیف یعنی احتمال برتری مشاهدهٔ درمان بر کنترل منهای برعکس."}
