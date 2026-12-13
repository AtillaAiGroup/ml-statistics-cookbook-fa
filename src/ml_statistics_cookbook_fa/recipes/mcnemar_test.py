"""آزمون McNemar — McNemar test.

FA: مقایسهٔ زوجی دو طبقه‌بند فقط بر اساس نمونه‌های اختلافی b و c.
EN: Paired comparison of two classifiers from discordant counts b, c:
exact two-sided binomial p plus continuity-corrected chi-square.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

__all__ = ["mcnemar_counts", "mcnemar_test", "demo"]


def mcnemar_counts(y_true: Sequence[int], pred_a: Sequence[int],
                   pred_b: Sequence[int]) -> tuple[int, int]:
    """Return (b, c): b = only A correct, c = only B correct."""
    if not (len(y_true) == len(pred_a) == len(pred_b)):
        raise ValueError("length mismatch")
    b = sum(1 for t, a, bb in zip(y_true, pred_a, pred_b) if a == t and bb != t)
    c = sum(1 for t, a, bb in zip(y_true, pred_a, pred_b) if a != t and bb == t)
    return b, c


def mcnemar_test(y_true: Sequence[int], pred_a: Sequence[int],
                 pred_b: Sequence[int]) -> dict:
    """Exact + chi-square McNemar; H0: both models err at the same rate."""
    b, c = mcnemar_counts(y_true, pred_a, pred_b)
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "p_exact": 1.0, "chi2_cc": 0.0, "p_chi2": 1.0}
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    p_exact = min(1.0, 2 * tail)
    chi2 = (abs(b - c) - 1) ** 2 / n
    p_chi2 = math.erfc(math.sqrt(chi2 / 2))  # chi-square df=1 survival
    acc_a = sum(1 for t, a in zip(y_true, pred_a) if a == t) / len(y_true)
    acc_b = sum(1 for t, bb in zip(y_true, pred_b) if bb == t) / len(y_true)
    return {"b": b, "c": c, "p_exact": p_exact, "chi2_cc": chi2,
            "p_chi2": p_chi2, "accuracy_a": acc_a, "accuracy_b": acc_b}


def demo(seed: int = 42) -> dict:
    """Seeded demo: model A 85% accurate, model B 78%, same 300 cases."""
    rng = random.Random(seed)
    y = [rng.randrange(2) for _ in range(300)]
    pred_a = [t if rng.random() < 0.85 else 1 - t for t in y]
    pred_b = [t if rng.random() < 0.78 else 1 - t for t in y]
    res = mcnemar_test(y, pred_a, pred_b)
    return {"data": "SYNTHETIC paired predictions n=300, seed=42",
            "b_only_a_correct": res["b"], "c_only_b_correct": res["c"],
            "accuracy_a": round(res["accuracy_a"], 4),
            "accuracy_b": round(res["accuracy_b"], 4),
            "p_exact": round(res["p_exact"], 4),
            "p_chi2_cc": round(res["p_chi2"], 4)}
