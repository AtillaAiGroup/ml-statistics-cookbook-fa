"""آزمون DeLong — DeLong paired-AUC test.

FA: مقایسهٔ AUC دو مدل روی همان نمونه‌ها با واریانس درستِ اختلاف.
EN: Compare two AUCs on the same samples (DeLong, DeLong &
Clarke-Pearson, 1988) via structural components V10/V01.
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Sequence

from .._common import check_binary, norm_cdf

__all__ = ["delong_test", "demo"]


def _psi(a: float, b: float) -> float:
    return 1.0 if a > b else 0.5 if a == b else 0.0


def _components(pos: list[float], neg: list[float]) -> tuple[float, list[float], list[float]]:
    v10 = [statistics.fmean(_psi(p, n) for n in neg) for p in pos]
    v01 = [statistics.fmean(_psi(p, n) for p in pos) for n in neg]
    return statistics.fmean(v10), v10, v01


def _cov(xs: list[float], ys: list[float]) -> float:
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (len(xs) - 1)


def delong_test(y_true: Sequence[int], scores_a: Sequence[float],
                scores_b: Sequence[float]) -> dict:
    """DeLong z-test for AUC(A) - AUC(B) on paired samples."""
    y, a = check_binary(y_true, scores_a, require_prob=False)
    _, b = check_binary(y_true, scores_b, require_prob=False)
    pos_a = [s for s, t in zip(a, y) if t == 1]
    neg_a = [s for s, t in zip(a, y) if t == 0]
    pos_b = [s for s, t in zip(b, y) if t == 1]
    neg_b = [s for s, t in zip(b, y) if t == 0]
    if len(pos_a) < 2 or len(neg_a) < 2:
        raise ValueError("need at least 2 positives and 2 negatives")
    auc_a, v10_a, v01_a = _components(pos_a, neg_a)
    auc_b, v10_b, v01_b = _components(pos_b, neg_b)
    var = ((_cov(v10_a, v10_a) + _cov(v10_b, v10_b) - 2 * _cov(v10_a, v10_b)) / len(pos_a)
           + (_cov(v01_a, v01_a) + _cov(v01_b, v01_b) - 2 * _cov(v01_a, v01_b)) / len(neg_a))
    diff = auc_a - auc_b
    if var <= 0:
        z = 0.0 if diff == 0 else math.copysign(math.inf, diff)
    else:
        z = diff / math.sqrt(var)
    p = 2 * (1 - norm_cdf(abs(z))) if math.isfinite(z) else 0.0
    half = 1.959964 * math.sqrt(max(var, 0.0))
    return {"auc_a": auc_a, "auc_b": auc_b, "difference": diff,
            "ci_95": (diff - half, diff + half), "z": z, "p_value": p}


def demo(seed: int = 42) -> dict:
    """Seeded demo: two synthetic models on the same 400 cases."""
    rng = random.Random(seed)
    y, a, b = [], [], []
    for _ in range(400):
        label = 1 if rng.random() < 0.35 else 0
        y.append(label)
        a.append(rng.betavariate(5, 2) if label else rng.betavariate(2, 5))
        b.append(rng.betavariate(4, 2.5) if label else rng.betavariate(2.5, 4))
    res = delong_test(y, a, b)
    return {"data": "SYNTHETIC paired scores n=400, seed=42",
            "auc_a": round(res["auc_a"], 4), "auc_b": round(res["auc_b"], 4),
            "difference": round(res["difference"], 4),
            "ci_95": [round(v, 4) for v in res["ci_95"]],
            "z": round(res["z"], 3), "p_value": round(res["p_value"], 4)}
