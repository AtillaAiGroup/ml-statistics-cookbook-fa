"""آزمون A/B بیزی — Bayesian A/B (Beta posterior).

FA: احتمال برتری B بر A و بازهٔ معتبر uplift از پسین بتا.
EN: P(B > A) and credible intervals from Beta posteriors, computed by
numerical integration over the regularised incomplete beta function
(continued fraction) — no Monte Carlo noise.
"""

from __future__ import annotations

import math

__all__ = ["beta_cdf", "beta_ppf", "prob_b_beats_a", "bayesian_ab", "demo"]


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Numerical Recipes)."""
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d;  d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c;  c = c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d;  d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c;  c = c if abs(c) > 1e-300 else 1e-300
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def beta_cdf(x: float, a: float, b: float) -> float:
    """Regularised incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
              + a * math.log(x) + b * math.log(1 - x))
    bt = math.exp(log_bt)
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1 - bt * _betacf(b, a, 1 - x) / b


def beta_ppf(q: float, a: float, b: float) -> float:
    """Beta quantile by bisection on beta_cdf."""
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if beta_cdf(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _beta_pdf(x: float, a: float, b: float) -> float:
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return math.exp((a - 1) * math.log(x) + (b - 1) * math.log(1 - x)
                    - (math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)))


def prob_b_beats_a(a_success: int, a_n: int, b_success: int, b_n: int,
                   prior: tuple[float, float] = (1.0, 1.0)) -> float:
    """P(theta_B > theta_A) = integral pdf_B(x) * CDF_A(x) dx (Simpson)."""
    aa, ab = prior[0] + a_success, prior[1] + a_n - a_success
    ba, bb = prior[0] + b_success, prior[1] + b_n - b_success
    n_steps = 2000
    h = 1.0 / n_steps
    total = 0.0
    for i in range(n_steps + 1):
        x = i * h
        weight = 1 if i in (0, n_steps) else (4 if i % 2 else 2)
        total += weight * _beta_pdf(x, ba, bb) * beta_cdf(x, aa, ab)
    return total * h / 3


def bayesian_ab(a_success: int, a_n: int, b_success: int, b_n: int,
                prior: tuple[float, float] = (1.0, 1.0)) -> dict:
    """Posterior means, 95% credible intervals, and P(B beats A)."""
    def arm(s: int, n: int) -> dict:
        a, b = prior[0] + s, prior[1] + n - s
        return {"rate": s / n, "posterior_mean": a / (a + b),
                "ci_95": (beta_ppf(0.025, a, b), beta_ppf(0.975, a, b))}
    return {"arm_a": arm(a_success, a_n), "arm_b": arm(b_success, b_n),
            "prob_b_beats_a": prob_b_beats_a(a_success, a_n, b_success, b_n, prior)}


def demo(seed: int = 42) -> dict:
    """Deterministic demo: A 120/1000 vs B 145/1000 conversions."""
    res = bayesian_ab(120, 1000, 145, 1000)
    def fmt(arm: dict) -> dict:
        return {"rate": arm["rate"],
                "posterior_mean": round(arm["posterior_mean"], 4),
                "ci_95": [round(v, 4) for v in arm["ci_95"]]}
    return {"data": "A 120/1000 vs B 145/1000, uniform Beta(1,1) prior",
            "arm_a": fmt(res["arm_a"]), "arm_b": fmt(res["arm_b"]),
            "prob_b_beats_a": round(res["prob_b_beats_a"], 4),
            "note_fa": "احتمال برتری را کنار اندازهٔ uplift بخوانید، نه به‌تنهایی."}
