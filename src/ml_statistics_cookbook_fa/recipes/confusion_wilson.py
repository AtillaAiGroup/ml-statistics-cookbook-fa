"""ماتریس درهم‌ریختگی و ویلسون — Confusion metrics + Wilson CI.

FA: حساسیت/ویژگی/PPV/NPV با فاصلهٔ اطمینان ویلسون برای هر نسبت.
EN: Sensitivity/specificity/PPV/NPV, each with a Wilson score
interval — well-behaved near 0 and 1, unlike the Wald interval.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

from .._common import check_binary, norm_ppf

__all__ = ["confusion_counts", "wilson_ci", "threshold_metrics", "demo"]


def confusion_counts(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    """TP/FP/TN/FN counts."""
    if len(y_true) != len(y_pred):
        raise ValueError("length mismatch")
    return {
        "tp": sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1),
        "fp": sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1),
        "tn": sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0),
        "fn": sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0),
    }


def wilson_ci(successes: int, n: int, *, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("need 0 <= successes <= n, n > 0")
    z = norm_ppf(1 - alpha / 2)
    p = successes / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo = 0.0 if successes == 0 else max(0.0, centre - half)
    hi = 1.0 if successes == n else min(1.0, centre + half)
    return (lo, hi)


def _ratio(num: int, den: int) -> dict:
    if den == 0:
        return {"value": None, "ci_95": None, "n": 0}
    return {"value": num / den, "ci_95": wilson_ci(num, den), "n": den}


def threshold_metrics(y_true: Sequence[int], y_score: Sequence[float],
                      threshold: float = 0.5) -> dict:
    """Confusion counts + sensitivity/specificity/PPV/NPV/F1 with Wilson CIs."""
    y, s = check_binary(y_true, y_score, require_prob=False)
    pred = [1 if v >= threshold else 0 for v in s]
    c = confusion_counts(y, pred)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    return {"threshold": threshold, **c,
            "sensitivity": _ratio(tp, tp + fn),
            "specificity": _ratio(tn, tn + fp),
            "ppv": _ratio(tp, tp + fp),
            "npv": _ratio(tn, tn + fn),
            "accuracy": _ratio(tp + tn, len(y)),
            "f1": f1}


def demo(seed: int = 42) -> dict:
    """Seeded demo: synthetic screening scores at threshold 0.5."""
    rng = random.Random(seed)
    y, s = [], []
    for _ in range(400):
        label = 1 if rng.random() < 0.25 else 0
        y.append(label)
        s.append(rng.betavariate(5, 2) if label else rng.betavariate(2, 5))
    res = threshold_metrics(y, s, 0.5)
    def fmt(m: dict) -> dict:
        return {"value": round(m["value"], 4),
                "ci_95": [round(v, 4) for v in m["ci_95"]], "n": m["n"]}
    return {"data": "SYNTHETIC n=400, 25% positives, threshold 0.5, seed=42",
            "counts": {k: res[k] for k in ("tp", "fp", "tn", "fn")},
            "sensitivity": fmt(res["sensitivity"]),
            "specificity": fmt(res["specificity"]),
            "ppv": fmt(res["ppv"]), "npv": fmt(res["npv"]),
            "f1": round(res["f1"], 4)}
