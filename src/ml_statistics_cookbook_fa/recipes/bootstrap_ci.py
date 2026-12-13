"""فاصلهٔ اطمینان بوت‌استرپ (صدکی و BCa) — Bootstrap CI (percentile + BCa-lite).

FA: تقریب توزیع نمونه‌گیری هر آماره با نمونه‌گیری مجدد با جایگذاری؛
BCa سوگیری و چولگی را با z0 و شتاب جک‌نایف تصحیح می‌کند.
EN: Approximate the sampling distribution of any statistic by resampling
with replacement; BCa corrects bias (z0) and skewness (jackknife
acceleration). Seeded, hence exactly reproducible.
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Callable, Sequence

from .._common import norm_cdf, norm_ppf, quantile

__all__ = ["bootstrap_ci", "demo"]


def bootstrap_ci(
    data: Sequence[float],
    statistic: Callable[[list[float]], float] = statistics.fmean,
    *,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """Percentile and BCa bootstrap confidence intervals for ``statistic``.

    BCa adjusted levels use z0 = Phi^-1(P(theta* < theta_hat)) and the
    jackknife acceleration a. Degenerate (constant) data returns the
    point estimate as both bounds instead of dividing by zero.
    """
    values = [float(v) for v in data]
    n = len(values)
    if n < 2:
        raise ValueError("need at least 2 observations")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    estimate = statistic(values)
    rng = random.Random(seed)
    boot = sorted(
        statistic([values[rng.randrange(n)] for _ in range(n)])
        for _ in range(n_bootstrap)
    )
    pct = (quantile(boot, alpha / 2), quantile(boot, 1 - alpha / 2))
    if boot[0] == boot[-1]:
        return {"estimate": estimate, "percentile_ci": pct, "bca_ci": pct,
                "n_bootstrap": n_bootstrap, "alpha": alpha, "seed": seed}
    # Bias correction.
    prop_below = sum(1 for b in boot if b < estimate) / n_bootstrap
    prop_below = min(max(prop_below, 0.5 / n_bootstrap), 1 - 0.5 / n_bootstrap)
    z0 = norm_ppf(prop_below)
    # Jackknife acceleration.
    jack = [statistic(values[:i] + values[i + 1:]) for i in range(n)]
    jack_mean = statistics.fmean(jack)
    num = sum((jack_mean - j) ** 3 for j in jack)
    den = 6.0 * (sum((jack_mean - j) ** 2 for j in jack) ** 1.5)
    accel = num / den if den else 0.0
    levels = []
    for z in (norm_ppf(alpha / 2), norm_ppf(1 - alpha / 2)):
        denom = 1.0 - accel * (z0 + z)
        levels.append(norm_cdf(z0 + (z0 + z) / denom) if denom else norm_cdf(z0 + z))
    bca = (quantile(boot, min(max(levels[0], 0.0), 1.0)),
           quantile(boot, min(max(levels[1], 0.0), 1.0)))
    return {"estimate": estimate, "percentile_ci": pct, "bca_ci": bca,
            "z0": z0, "acceleration": accel,
            "n_bootstrap": n_bootstrap, "alpha": alpha, "seed": seed}


def demo(seed: int = 42) -> dict:
    """Seeded demo: mean of 80 synthetic reaction times (ms), right-skewed."""
    rng = random.Random(seed)
    data = [round(math.exp(rng.gauss(5.3, 0.45)), 2) for _ in range(80)]
    res = bootstrap_ci(data, n_bootstrap=2000, seed=seed)
    med = bootstrap_ci(data, statistics.median, n_bootstrap=2000, seed=seed)
    return {
        "data": "SYNTHETIC log-normal reaction times, n=80, seed=42",
        "mean": round(res["estimate"], 2),
        "mean_percentile_95ci": [round(v, 2) for v in res["percentile_ci"]],
        "mean_bca_95ci": [round(v, 2) for v in res["bca_ci"]],
        "median": round(med["estimate"], 2),
        "median_bca_95ci": [round(v, 2) for v in med["bca_ci"]],
        "note_fa": "چولگی راست باعث می‌شود BCa از صدکی جابه‌جا شود.",
    }
