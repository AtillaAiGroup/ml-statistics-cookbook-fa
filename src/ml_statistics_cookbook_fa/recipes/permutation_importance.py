"""اهمیت جایگشتی ویژگی — Permutation importance.

FA: افت عملکرد مدل پس از به‌هم‌ریختن هر ستون؛ مدل-ناوابسته.
EN: Performance drop after shuffling each column; model-agnostic,
SHAP-like in spirit (reliance, not causation). Repeated shuffles
give a mean and spread per feature.
"""

from __future__ import annotations

import random
import statistics
from typing import Callable, Sequence

__all__ = ["permutation_importance", "demo"]


def _accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    return sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)


def permutation_importance(
    predict_fn: Callable[[list[list[float]]], list[int]],
    X: Sequence[Sequence[float]],
    y: Sequence[int],
    *,
    n_repeats: int = 10,
    seed: int = 42,
    feature_names: Sequence[str] | None = None,
) -> dict:
    """Mean accuracy drop per feature over repeated column shuffles."""
    rows = [list(map(float, r)) for r in X]
    labels = [int(v) for v in y]
    if not rows or len(rows) != len(labels):
        raise ValueError("X/y length mismatch")
    baseline = _accuracy(labels, predict_fn(rows))
    rng = random.Random(seed)
    names = list(feature_names) if feature_names else [f"x{j}" for j in range(len(rows[0]))]
    results = {}
    for j, name in enumerate(names):
        drops = []
        column = [r[j] for r in rows]
        for _ in range(n_repeats):
            shuffled = column[:]
            rng.shuffle(shuffled)
            X_perm = [r[:j] + [shuffled[i]] + r[j + 1:] for i, r in enumerate(rows)]
            drops.append(baseline - _accuracy(labels, predict_fn(X_perm)))
        results[name] = {"importance": statistics.fmean(drops),
                         "std": statistics.pstdev(drops) if len(drops) > 1 else 0.0}
    ranking = sorted(results, key=lambda k: -results[k]["importance"])
    return {"baseline_accuracy": baseline, "importance": results, "ranking": ranking}


def demo(seed: int = 42) -> dict:
    """Seeded demo: label driven by x0 (+weak x1); x2/x3 are pure noise."""
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(600):
        x0, x1, x2, x3 = (rng.gauss(0, 1) for _ in range(4))
        label = 1 if x0 + 0.4 * x1 + rng.gauss(0, 0.6) > 0 else 0
        X.append([x0, x1, x2, x3]); y.append(label)
    predict = lambda rows: [1 if r[0] + 0.4 * r[1] > 0 else 0 for r in rows]  # noqa: E731
    res = permutation_importance(predict, X, y, seed=seed,
                                 feature_names=["x0_signal", "x1_weak", "x2_noise", "x3_noise"])
    return {"data": "SYNTHETIC n=600, y from x0+0.4*x1, seed=42",
            "baseline_accuracy": round(res["baseline_accuracy"], 4),
            "importance": {k: round(v["importance"], 4)
                           for k, v in res["importance"].items()},
            "ranking": res["ranking"]}
