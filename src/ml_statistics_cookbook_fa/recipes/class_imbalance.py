"""شاخص‌های عدم‌توازن کلاس — Class-imbalance metrics.

FA: PR-AUC، دقت متوازن و MCC؛ پادزهر دقت خام گمراه‌کننده.
EN: Average precision (PR-AUC), balanced accuracy, and MCC — the
antidote to misleading raw accuracy under class imbalance.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

from .._common import check_binary

__all__ = ["average_precision", "balanced_accuracy", "matthews_corrcoef", "demo"]


def average_precision(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Step-wise PR area: sum_t (Recall_t - Recall_{t-1}) * Precision_t.

    Tied scores are grouped at one threshold (non-interpolated AP).
    Baseline (random ranking) equals the prevalence.
    """
    y, s = check_binary(y_true, y_score, require_prob=False)
    n_pos = sum(y)
    if n_pos == 0:
        raise ValueError("average precision needs at least one positive")
    order = sorted(range(len(y)), key=lambda i: -s[i])
    tp = fp = 0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and s[order[j]] == s[order[i]]:
            if y[order[j]]:
                tp += 1
            else:
                fp += 1
            j += 1
        recall = tp / n_pos
        ap += (recall - prev_recall) * (tp / (tp + fp))
        prev_recall = recall
        i = j
    return ap


def _counts(y_true: Sequence[int], y_pred: Sequence[int]) -> tuple[int, int, int, int]:
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
    return tp, fp, tn, fn


def balanced_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """(Sensitivity + Specificity) / 2; 0.5 for the all-negative trick."""
    tp, fp, tn, fn = _counts(y_true, y_pred)
    if tp + fn == 0 or tn + fp == 0:
        raise ValueError("need both classes present")
    return 0.5 * (tp / (tp + fn) + tn / (tn + fp))


def matthews_corrcoef(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """MCC in [-1, 1]: 1 perfect, 0 random/trivial, -1 perfectly wrong."""
    tp, fp, tn, fn = _counts(y_true, y_pred)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / den if den else 0.0


def demo(seed: int = 42) -> dict:
    """Seeded demo: 5% prevalence; trivial model vs a real ranker."""
    rng = random.Random(seed)
    y, s = [], []
    for _ in range(2000):
        label = 1 if rng.random() < 0.05 else 0
        y.append(label)
        s.append(rng.betavariate(5, 2) if label else rng.betavariate(2, 5))
    prevalence = sum(y) / len(y)
    trivial = [0] * len(y)
    pred = [1 if v >= 0.5 else 0 for v in s]
    return {"data": "SYNTHETIC n=2000, ~5% positives, seed=42",
            "prevalence": round(prevalence, 4),
            "trivial_all_negative": {
                "accuracy": round(1 - prevalence, 4),
                "balanced_accuracy": round(balanced_accuracy(y, trivial), 4),
                "mcc": round(matthews_corrcoef(y, trivial), 4)},
            "real_model": {
                "accuracy": round(sum(a == b for a, b in zip(y, pred)) / len(y), 4),
                "pr_auc": round(average_precision(y, s), 4),
                "pr_auc_baseline_prevalence": round(prevalence, 4),
                "balanced_accuracy": round(balanced_accuracy(y, pred), 4),
                "mcc": round(matthews_corrcoef(y, pred), 4)}}
