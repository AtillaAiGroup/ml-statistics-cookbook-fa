"""دام‌های CV و نشت — Cross-validation pitfalls & leakage demo.

FA: انتخاب ویژگی روی کل داده (نشتی) در برابر داخل هر فولد (صادقانه).
EN: Feature selection on all data (leaky) vs inside each fold (honest),
on pure-noise features with random labels: any accuracy above 0.5 in
the leaky arm is manufactured optimism.
"""

from __future__ import annotations

import random
import statistics

__all__ = ["kfold_indices", "demo"]


def kfold_indices(n: int, n_splits: int = 5, *, seed: int = 42,
                  shuffle: bool = True) -> list[tuple[list[int], list[int]]]:
    """K-fold (train, test) index pairs; test folds partition range(n)."""
    if n_splits < 2 or n < n_splits:
        raise ValueError("need n >= n_splits >= 2")
    idx = list(range(n))
    if shuffle:
        random.Random(seed).shuffle(idx)
    folds, base, extra = [], n // n_splits, n % n_splits
    start = 0
    for k in range(n_splits):
        size = base + (1 if k < extra else 0)
        test = idx[start:start + size]
        train = idx[:start] + idx[start + size:]
        folds.append((train, test))
        start += size
    return folds


def _best_feature(X: list[list[float]], y: list[int], rows: list[int]) -> int:
    """Feature whose class-mean difference is largest on ``rows``."""
    best_j, best_gap = 0, -1.0
    for j in range(len(X[0])):
        pos = [X[i][j] for i in rows if y[i] == 1]
        neg = [X[i][j] for i in rows if y[i] == 0]
        gap = abs(statistics.fmean(pos) - statistics.fmean(neg))
        if gap > best_gap:
            best_j, best_gap = j, gap
    return best_j


def _cv_accuracy(X: list[list[float]], y: list[int], *, leaky: bool,
                 seed: int = 42) -> float:
    n = len(y)
    fixed_j = _best_feature(X, y, list(range(n))) if leaky else None
    correct = 0
    for train, test in kfold_indices(n, 5, seed=seed):
        j = fixed_j if leaky else _best_feature(X, y, train)
        pos = [X[i][j] for i in train if y[i] == 1]
        neg = [X[i][j] for i in train if y[i] == 0]
        threshold = (statistics.fmean(pos) + statistics.fmean(neg)) / 2
        direction = 1 if statistics.fmean(pos) > statistics.fmean(neg) else -1
        for i in test:
            pred = 1 if direction * (X[i][j] - threshold) > 0 else 0
            correct += pred == y[i]
    return correct / n


def demo(seed: int = 42) -> dict:
    """Seeded demo: 60 samples, 200 pure-noise features, random labels."""
    rng = random.Random(seed)
    n, n_features = 60, 200
    X = [[rng.gauss(0, 1) for _ in range(n_features)] for _ in range(n)]
    y = [rng.randrange(2) for _ in range(n)]
    leaky = _cv_accuracy(X, y, leaky=True, seed=seed)
    honest = _cv_accuracy(X, y, leaky=False, seed=seed)
    return {"data": "SYNTHETIC pure noise: n=60, 200 features, random labels, seed=42",
            "true_accuracy": 0.5,
            "leaky_cv_accuracy": round(leaky, 4),
            "honest_cv_accuracy": round(honest, 4),
            "note_fa": "هیچ سیگنالی نیست؛ هر دقت بالاتر از ۰٫۵ در بازوی نشتی، ساختهٔ نشت است."}
