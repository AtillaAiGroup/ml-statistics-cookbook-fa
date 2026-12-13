"""ROC و AUC از صفر — ROC / AUC from scratch.

FA: AUC رتبه‌ای با مدیریت گره‌ها و منحنی ROC در همهٔ آستانه‌ها.
EN: Rank-based AUC (Mann-Whitney, average ranks for ties) and the
full ROC curve. AUC = P(score_pos > score_neg) + 0.5*P(equal).
"""

from __future__ import annotations

import random
from typing import Sequence

from .._common import check_binary

__all__ = ["roc_auc", "roc_curve", "youden_threshold", "demo"]


def roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """AUC via average ranks: (sum ranks of positives - n_pos(n_pos+1)/2)
    divided by n_pos*n_neg. 1.0 perfect, 0.5 random, 0.0 reversed."""
    y, s = check_binary(y_true, y_score, require_prob=False)
    n_pos, n_neg = sum(y), len(y) - sum(y)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC needs both classes")
    order = sorted(range(len(y)), key=lambda i: s[i])
    ranks = [0.0] * len(y)
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and s[order[j]] == s[order[i]]:
            j += 1
        avg_rank = (i + 1 + j) / 2  # ranks i+1..j averaged
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    rank_sum_pos = sum(r for r, t in zip(ranks, y) if t == 1)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def roc_curve(y_true: Sequence[int], y_score: Sequence[float]) -> list[dict]:
    """(threshold, FPR, TPR) at every distinct score, plus (inf, 0, 0)."""
    y, s = check_binary(y_true, y_score, require_prob=False)
    n_pos, n_neg = sum(y), len(y) - sum(y)
    points = [{"threshold": float("inf"), "fpr": 0.0, "tpr": 0.0}]
    tp = fp = 0
    for threshold in sorted(set(s), reverse=True):
        for t, v in zip(y, s):
            if v == threshold:
                if t:
                    tp += 1
                else:
                    fp += 1
        points.append({"threshold": threshold, "fpr": fp / n_neg, "tpr": tp / n_pos})
    return points


def youden_threshold(y_true: Sequence[int], y_score: Sequence[float]) -> dict:
    """Threshold maximising Youden's J = TPR - FPR (ties: higher TPR)."""
    best = max(roc_curve(y_true, y_score)[1:],
               key=lambda p: (p["tpr"] - p["fpr"], p["tpr"]))
    return {"threshold": best["threshold"], "tpr": best["tpr"],
            "fpr": best["fpr"], "youden_j": best["tpr"] - best["fpr"]}


def demo(seed: int = 42) -> dict:
    """Seeded demo: synthetic scores, AUC + Youden operating point."""
    rng = random.Random(seed)
    y, s = [], []
    for _ in range(500):
        label = 1 if rng.random() < 0.3 else 0
        y.append(label)
        s.append(rng.betavariate(5, 2) if label else rng.betavariate(2, 5))
    yd = youden_threshold(y, s)
    return {"data": "SYNTHETIC n=500, 30% positives, seed=42",
            "auc": round(roc_auc(y, s), 4),
            "youden": {k: round(v, 4) for k, v in yd.items()},
            "roc_points": len(roc_curve(y, s))}
