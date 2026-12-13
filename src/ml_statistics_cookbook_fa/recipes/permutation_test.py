"""آزمون جایگشت — Permutation test.

FA: شبیه‌سازی مستقیم فرض صفر با به‌هم‌ریختن برچسب گروه‌ها.
EN: Simulate the null hypothesis by shuffling group labels; valid for
any statistic, no distributional assumptions. p uses (k+1)/(B+1).
"""

from __future__ import annotations

import random
import statistics
from typing import Callable, Sequence

__all__ = ["permutation_test", "demo"]


def permutation_test(
    group_a: Sequence[float],
    group_b: Sequence[float],
    statistic: Callable[[list[float], list[float]], float] | None = None,
    *,
    n_permutations: int = 5000,
    seed: int = 42,
    alternative: str = "two-sided",
) -> dict:
    """Two-sample permutation test; default statistic is mean(A) - mean(B)."""
    a, b = [float(v) for v in group_a], [float(v) for v in group_b]
    if not a or not b:
        raise ValueError("both groups must be non-empty")
    stat = statistic or (lambda x, y: statistics.fmean(x) - statistics.fmean(y))
    observed = stat(a, b)
    pooled = a + b
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_permutations):
        rng.shuffle(pooled)
        perm = stat(pooled[: len(a)], pooled[len(a):])
        if alternative == "two-sided":
            extreme += abs(perm) >= abs(observed)
        elif alternative == "greater":
            extreme += perm >= observed
        elif alternative == "less":
            extreme += perm <= observed
        else:
            raise ValueError("alternative must be two-sided/greater/less")
    return {"observed": observed, "p_value": (extreme + 1) / (n_permutations + 1),
            "n_permutations": n_permutations, "alternative": alternative, "seed": seed}


def demo(seed: int = 42) -> dict:
    """Seeded demo: synthetic conversion values, treatment vs control."""
    rng = random.Random(seed)
    control = [rng.gauss(10.0, 2.5) for _ in range(30)]
    treatment = [rng.gauss(11.4, 2.5) for _ in range(30)]
    res = permutation_test(treatment, control, n_permutations=5000, seed=seed)
    return {"data": "SYNTHETIC n=30+30, true shift +1.4, seed=42",
            "mean_treatment": round(statistics.fmean(treatment), 3),
            "mean_control": round(statistics.fmean(control), 3),
            "observed_diff": round(res["observed"], 3),
            "p_value": round(res["p_value"], 4)}
