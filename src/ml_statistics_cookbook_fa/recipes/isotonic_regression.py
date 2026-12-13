"""رگرسیون ایزوتونیک — Isotonic regression (PAVA).

FA: بهترین برازش یکنواخت غیرنزولی با الگوریتم ادغام بلوک‌های ناقض.
EN: Best non-decreasing least-squares fit via the Pool Adjacent
Violators Algorithm (weighted). Used for non-parametric calibration.
"""

from __future__ import annotations

import random
from typing import Sequence

from .calibration_ece import expected_calibration_error

__all__ = ["pava", "fit_isotonic", "isotonic_predict", "demo"]


def pava(values: Sequence[float], weights: Sequence[float] | None = None) -> list[float]:
    """Pool Adjacent Violators: isotonic (non-decreasing) fit of ``values``."""
    vals = [float(v) for v in values]
    wts = [float(w) for w in weights] if weights is not None else [1.0] * len(vals)
    if len(vals) != len(wts) or not vals:
        raise ValueError("values/weights must be non-empty and equal length")
    blocks: list[list[float]] = []  # [weighted_sum, weight, count]
    for v, w in zip(vals, wts):
        blocks.append([v * w, w, 1])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]
                                    > blocks[-1][0] / blocks[-1][1]):
            top = blocks.pop()
            blocks[-1][0] += top[0]; blocks[-1][1] += top[1]; blocks[-1][2] += top[2]
    out: list[float] = []
    for total, w, count in blocks:
        out.extend([total / w] * int(count))
    return out


def fit_isotonic(scores: Sequence[float], y_true: Sequence[int]) -> dict:
    """Fit calibration map score -> P(y=1): sort, group ties, run PAVA."""
    pairs = sorted(zip((float(s) for s in scores), (int(v) for v in y_true)))
    if not pairs:
        raise ValueError("empty input")
    xs: list[float] = []; sums: list[float] = []; counts: list[float] = []
    for s, y in pairs:
        if xs and s == xs[-1]:
            sums[-1] += y; counts[-1] += 1
        else:
            xs.append(s); sums.append(float(y)); counts.append(1.0)
    fitted = pava([s / c for s, c in zip(sums, counts)], counts)
    return {"x": xs, "y": [min(1.0, max(0.0, v)) for v in fitted]}


def isotonic_predict(model: dict, scores: Sequence[float]) -> list[float]:
    """Step-function prediction (nearest fitted block at or below score)."""
    import bisect
    xs, ys = model["x"], model["y"]
    out = []
    for s in scores:
        i = bisect.bisect_right(xs, float(s)) - 1
        out.append(ys[min(max(i, 0), len(ys) - 1)])
    return out


def demo(seed: int = 42) -> dict:
    """Seeded demo: irregular (S-shaped) miscalibration, isotonic vs raw."""
    rng = random.Random(seed)
    def gen(n: int) -> tuple[list[int], list[float]]:
        y, s = [], []
        for _ in range(n):
            true_p = rng.betavariate(2, 2)
            y.append(1 if rng.random() < true_p else 0)
            s.append(min(0.99, max(0.01, 0.5 + 0.9 * (true_p - 0.5))))  # stretched
        return y, s
    y_cal, s_cal = gen(1500)
    y_test, s_test = gen(2000)
    probs = isotonic_predict(fit_isotonic(s_cal, y_cal), s_test)
    return {"data": "SYNTHETIC stretched scores, cal n=1500, test n=2000, seed=42",
            "ece_before": round(expected_calibration_error(y_test, s_test), 4),
            "ece_after": round(expected_calibration_error(y_test, probs), 4),
            "pava_example_[3,1,2]": pava([3, 1, 2])}
