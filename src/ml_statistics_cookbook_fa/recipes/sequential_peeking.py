"""نگاه مکرر و تورم آلفا — Sequential testing / peeking demo.

FA: شبیه‌سازی زیر فرض صفر: نرخ «معناداری» با نگاه مکرر چقدر باد می‌کند؟
EN: Under the null, how often does repeated peeking (stop at first
p < alpha) declare a winner? Compared with a single final look and
with a Pocock-style constant boundary.
"""

from __future__ import annotations

import math
import random

from .._common import norm_cdf, norm_ppf

__all__ = ["simulate_peeking", "demo"]


def _two_prop_z(a_succ: int, b_succ: int, n: int) -> float:
    """Pooled two-proportion z-statistic, n per arm."""
    p_pool = (a_succ + b_succ) / (2 * n)
    if p_pool in (0.0, 1.0):
        return 0.0
    se = math.sqrt(2 * p_pool * (1 - p_pool) / n)
    return (b_succ / n - a_succ / n) / se


def simulate_peeking(*, n_looks: int = 10, per_look_per_arm: int = 100,
                     base_rate: float = 0.10, alpha: float = 0.05,
                     n_sims: int = 2000, seed: int = 42) -> dict:
    """Null simulation: both arms truly convert at ``base_rate``.

    Returns false-positive rates for: single final look, naive peeking
    (stop at first |z| > z_{1-alpha/2}), and a Pocock-style boundary
    (constant stricter z calibrated roughly for the number of looks).
    """
    rng = random.Random(seed)
    z_naive = norm_ppf(1 - alpha / 2)
    # Pocock constant boundary approximation for equally spaced looks.
    z_pocock = {1: 1.960, 2: 2.178, 3: 2.289, 4: 2.361, 5: 2.413,
                10: 2.568, 20: 2.672}.get(n_looks, 2.568)
    false_final = false_peek = false_pocock = 0
    for _ in range(n_sims):
        a_succ = b_succ = 0
        peeked = pococked = False
        for look in range(1, n_looks + 1):
            a_succ += sum(1 for _ in range(per_look_per_arm) if rng.random() < base_rate)
            b_succ += sum(1 for _ in range(per_look_per_arm) if rng.random() < base_rate)
            z = abs(_two_prop_z(a_succ, b_succ, look * per_look_per_arm))
            peeked = peeked or z > z_naive
            pococked = pococked or z > z_pocock
            if look == n_looks:
                false_final += z > z_naive
        false_peek += peeked
        false_pocock += pococked
    return {"n_looks": n_looks, "n_sims": n_sims, "alpha_nominal": alpha,
            "false_positive_final_look_only": false_final / n_sims,
            "false_positive_naive_peeking": false_peek / n_sims,
            "false_positive_pocock_boundary": false_pocock / n_sims,
            "z_naive": z_naive, "z_pocock": z_pocock}


def demo(seed: int = 42) -> dict:
    """Seeded demo: 10 daily looks, 100 users/arm/look, true effect zero."""
    res = simulate_peeking(n_looks=10, n_sims=2000, seed=seed)
    return {"data": "SYNTHETIC null A/B, both arms 10%, seed=42",
            "n_looks": res["n_looks"], "alpha_nominal": res["alpha_nominal"],
            "false_positive_final_look_only": round(res["false_positive_final_look_only"], 4),
            "false_positive_naive_peeking": round(res["false_positive_naive_peeking"], 4),
            "false_positive_pocock_boundary": round(res["false_positive_pocock_boundary"], 4),
            "note_fa": "نگاه مکرر بدون مرز ترتیبی، خطای ۵٪ را چند برابر می‌کند."}
