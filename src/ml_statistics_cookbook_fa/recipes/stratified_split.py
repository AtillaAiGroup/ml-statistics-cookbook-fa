"""تقسیم طبقه‌ای — Stratified train-test split.

FA: حفظ نسبت هر کلاس در آموزش و آزمون.
EN: Preserve each class proportion in train and test (per-class
shuffle + proportional allocation, at least one per class in test
when the class has >= 2 members).
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Hashable, Sequence

__all__ = ["stratified_train_test_split", "class_counts", "demo"]


def stratified_train_test_split(
    y: Sequence[Hashable], *, test_size: float = 0.25, seed: int = 42
) -> tuple[list[int], list[int]]:
    """Return (train_idx, test_idx) with class ratios preserved."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be in (0, 1)")
    rng = random.Random(seed)
    by_class: dict[Hashable, list[int]] = {}
    for i, label in enumerate(y):
        by_class.setdefault(label, []).append(i)
    train, test = [], []
    for label in sorted(by_class, key=str):
        idx = by_class[label][:]
        rng.shuffle(idx)
        n_test = round(len(idx) * test_size)
        if len(idx) >= 2:
            n_test = min(max(n_test, 1), len(idx) - 1)
        test.extend(idx[:n_test])
        train.extend(idx[n_test:])
    return sorted(train), sorted(test)


def class_counts(y: Sequence[Hashable], idx: Sequence[int]) -> dict:
    """Class -> count (and share) within the selected indices."""
    counts = Counter(y[i] for i in idx)
    total = len(idx)
    return {str(k): {"n": counts[k], "share": counts[k] / total if total else 0.0}
            for k in sorted(counts, key=str)}


def demo(seed: int = 42) -> dict:
    """Seeded demo: 90/10 imbalanced labels, stratified vs plain split."""
    rng = random.Random(seed)
    y = [1 if rng.random() < 0.10 else 0 for _ in range(1000)]
    train_idx, test_idx = stratified_train_test_split(y, test_size=0.25, seed=seed)
    plain = list(range(len(y)))
    rng.shuffle(plain)
    plain_test = plain[:250]
    def share(idx: list[int]) -> float:
        return round(sum(y[i] for i in idx) / len(idx), 4)
    return {"data": "SYNTHETIC n=1000, ~10% positives, seed=42",
            "overall_positive_share": share(list(range(len(y)))),
            "stratified_test_share": share(test_idx),
            "stratified_train_share": share(train_idx),
            "plain_random_test_share": share(plain_test),
            "test_counts": class_counts(y, test_idx)}
