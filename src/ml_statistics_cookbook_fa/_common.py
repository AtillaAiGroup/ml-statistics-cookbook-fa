"""Shared numeric helpers (stdlib only).

FA: ابزارهای عددی مشترک دستورها: چندک، توزیع نرمال، سیگموئید، اعتبارسنجی.
EN: Quantiles, normal CDF/PPF (Acklam approximation + erf CDF),
sigmoid, and binary-input validation shared by the recipes.
"""

from __future__ import annotations

import math
from typing import Sequence

__all__ = ["quantile", "norm_cdf", "norm_ppf", "sigmoid", "check_binary"]


def quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile of an already-sorted sequence."""
    if not sorted_values:
        raise ValueError("quantile of empty sequence")
    if q <= 0:
        return float(sorted_values[0])
    if q >= 1:
        return float(sorted_values[-1])
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[int(pos)])
    frac = pos - lo
    return float(sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac)


def norm_cdf(z: float) -> float:
    """Standard normal CDF via math.erf."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Standard normal quantile (Acklam's rational approximation,
    refined with one Halley step; accurate to ~1e-9)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285984469534e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    p_low, p_high = 0.02425, 1 - 0.02425
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
             ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    # One Halley refinement step.
    err = norm_cdf(x) - p
    pdf = math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    if pdf > 0:
        x -= err / pdf
    return x


def sigmoid(z: float) -> float:
    """Numerically stable logistic sigmoid."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def check_binary(y_true: Sequence[int], y_score: Sequence[float], *,
                 require_prob: bool = True) -> tuple[list[int], list[float]]:
    """Validate binary labels + scores; return them as plain lists."""
    y = [int(v) for v in y_true]
    s = [float(v) for v in y_score]
    if len(y) != len(s) or not y:
        raise ValueError("y_true/y_score length mismatch or empty")
    if any(v not in (0, 1) for v in y):
        raise ValueError("y_true must be 0/1")
    if require_prob and any(not 0.0 <= v <= 1.0 for v in s):
        raise ValueError("scores must be probabilities in [0, 1]")
    return y, s
