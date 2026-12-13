"""کالیبراسیون پلات — Platt scaling.

FA: برازش لجستیک تک‌متغیره روی امتیاز خام: p = sigmoid(a*s + b).
EN: One-variable logistic regression on the raw score,
p = sigmoid(a*s + b), fitted by Newton's method (IRLS) with a small
ridge for separable data. Fit on held-out data only.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

from .._common import check_binary, sigmoid
from .calibration_ece import expected_calibration_error

__all__ = ["fit_platt", "platt_predict", "demo"]


def fit_platt(scores: Sequence[float], y_true: Sequence[int], *,
              ridge: float = 1e-4, max_iter: int = 100) -> dict:
    """Fit p = sigmoid(a*s + b) by Newton's method. Returns {'a', 'b'}."""
    y, s = check_binary(y_true, scores, require_prob=False)
    a, b = 1.0, 0.0
    for _ in range(max_iter):
        ga = gb = haa = hab = hbb = 0.0
        for si, yi in zip(s, y):
            p = sigmoid(a * si + b)
            w = max(p * (1 - p), 1e-12)
            ga += (p - yi) * si; gb += (p - yi)
            haa += w * si * si; hab += w * si; hbb += w
        ga += ridge * a; haa += ridge
        det = haa * hbb - hab * hab
        if abs(det) < 1e-18:
            break
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        a -= da; b -= db
        if abs(da) + abs(db) < 1e-12:
            break
    return {"a": a, "b": b}


def platt_predict(model: dict, scores: Sequence[float]) -> list[float]:
    """Apply a fitted Platt model to raw scores."""
    return [sigmoid(model["a"] * float(s) + model["b"]) for s in scores]


def demo(seed: int = 42) -> dict:
    """Seeded demo: overconfident scores, Platt fitted on a calibration split."""
    rng = random.Random(seed)
    def gen(n: int) -> tuple[list[int], list[float]]:
        y, s = [], []
        for _ in range(n):
            true_p = rng.betavariate(2, 2)
            y.append(1 if rng.random() < true_p else 0)
            s.append(min(0.99, max(0.01, true_p ** 0.5)))  # inflated 'probability'
        return y, s
    y_cal, s_cal = gen(800)
    y_test, s_test = gen(2000)
    model = fit_platt(s_cal, y_cal)
    calibrated = platt_predict(model, s_test)
    return {"data": "SYNTHETIC overconfident scores, cal n=800, test n=2000, seed=42",
            "platt_a": round(model["a"], 4), "platt_b": round(model["b"], 4),
            "ece_before": round(expected_calibration_error(y_test, s_test), 4),
            "ece_after": round(expected_calibration_error(y_test, calibrated), 4)}
