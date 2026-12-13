"""بهینه‌سازی آستانه با هزینه — Threshold cost optimization.

FA: آستانه‌ای که هزینهٔ کل FP و FN را کمینه می‌کند، نه لزوماً ۰٫۵.
EN: The threshold minimising total cost = cost_fp*FP + cost_fn*FN
over all distinct scores. With calibrated probabilities the theory
says t* = cost_fp / (cost_fp + cost_fn); the empirical search below
needs no calibration assumption.
"""

from __future__ import annotations

import random
from typing import Sequence

from .._common import check_binary

__all__ = ["cost_at_threshold", "optimal_threshold", "demo"]


def cost_at_threshold(y_true: Sequence[int], y_score: Sequence[float],
                      threshold: float, *, cost_fp: float = 1.0,
                      cost_fn: float = 1.0) -> dict:
    """Confusion counts and total cost at one threshold."""
    y, s = check_binary(y_true, y_score, require_prob=False)
    fp = sum(1 for t, v in zip(y, s) if t == 0 and v >= threshold)
    fn = sum(1 for t, v in zip(y, s) if t == 1 and v < threshold)
    tp = sum(1 for t, v in zip(y, s) if t == 1 and v >= threshold)
    tn = sum(1 for t, v in zip(y, s) if t == 0 and v < threshold)
    return {"threshold": threshold, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "total_cost": cost_fp * fp + cost_fn * fn,
            "cost_per_case": (cost_fp * fp + cost_fn * fn) / len(y)}


def optimal_threshold(y_true: Sequence[int], y_score: Sequence[float], *,
                      cost_fp: float = 1.0, cost_fn: float = 1.0) -> dict:
    """Empirically cost-minimising threshold over distinct scores (+inf)."""
    y, s = check_binary(y_true, y_score, require_prob=False)
    candidates = sorted(set(s)) + [float("inf")]
    best = min((cost_at_threshold(y, s, t, cost_fp=cost_fp, cost_fn=cost_fn)
                for t in candidates),
               key=lambda r: (r["total_cost"], r["fp"]))
    best = dict(best)
    best["theoretical_threshold_if_calibrated"] = cost_fp / (cost_fp + cost_fn)
    best["cost_at_0.5"] = cost_at_threshold(
        y, s, 0.5, cost_fp=cost_fp, cost_fn=cost_fn)["total_cost"]
    return best


def demo(seed: int = 42) -> dict:
    """Seeded demo: fraud-like costs, a missed fraud costs 20x a false alarm."""
    rng = random.Random(seed)
    y, s = [], []
    for _ in range(3000):
        label = 1 if rng.random() < 0.03 else 0
        y.append(label)
        s.append(rng.betavariate(4, 2) if label else rng.betavariate(2, 6))
    res = optimal_threshold(y, s, cost_fp=1.0, cost_fn=20.0)
    return {"data": "SYNTHETIC fraud-like n=3000, 3% positives, seed=42",
            "cost_fp": 1.0, "cost_fn": 20.0,
            "optimal_threshold": round(res["threshold"], 4),
            "theoretical_threshold_if_calibrated": round(
                res["theoretical_threshold_if_calibrated"], 4),
            "total_cost_optimal": res["total_cost"],
            "total_cost_at_0.5": res["cost_at_0.5"],
            "fp_at_optimal": res["fp"], "fn_at_optimal": res["fn"],
            "note_fa": "آستانهٔ بهینه خیلی پایین‌تر از ۰٫۵ است، چون FN بیست برابر گران‌تر است."}
