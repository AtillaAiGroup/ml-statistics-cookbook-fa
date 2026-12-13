"""کالیبراسیون و ECE — Calibration & ECE.

FA: فاصلهٔ احتمال پیش‌بینی‌شده و نرخ واقعی، به‌تفکیک بازه.
EN: Gap between predicted probability and observed frequency, per bin.
ECE = sum_b (n_b/N) * |mean_pred_b - rate_b|; plus Brier and MCE.
"""

from __future__ import annotations

import random
from typing import Sequence

from .._common import check_binary

__all__ = ["calibration_bins", "expected_calibration_error", "brier_score", "demo"]


def calibration_bins(y_true: Sequence[int], y_score: Sequence[float],
                     n_bins: int = 10) -> list[dict]:
    """Equal-width bins over [0, 1]; last bin includes exactly 1.0."""
    y, p = check_binary(y_true, y_score)
    bins = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, v in enumerate(p) if lo <= v < hi or (b == n_bins - 1 and v == 1.0)]
        bins.append({"bin": b, "lo": lo, "hi": hi, "n": len(idx),
                     "mean_pred": (sum(p[i] for i in idx) / len(idx)) if idx else None,
                     "rate": (sum(y[i] for i in idx) / len(idx)) if idx else None})
    return bins


def expected_calibration_error(y_true: Sequence[int], y_score: Sequence[float],
                               n_bins: int = 10) -> float:
    """ECE in [0, 1]; 0 is perfectly calibrated (at this binning)."""
    bins = calibration_bins(y_true, y_score, n_bins)
    n = len(y_true)
    return sum((b["n"] / n) * abs(b["mean_pred"] - b["rate"])
               for b in bins if b["n"])


def brier_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Mean squared probability error; mixes calibration + discrimination."""
    y, p = check_binary(y_true, y_score)
    return sum((pi - yi) ** 2 for yi, pi in zip(y, p)) / len(y)


def demo(seed: int = 42) -> dict:
    """Seeded demo: overconfident synthetic scores (squared probabilities)."""
    rng = random.Random(seed)
    y, p = [], []
    for _ in range(2000):
        true_p = rng.betavariate(2, 2)
        y.append(1 if rng.random() < true_p else 0)
        p.append(round(min(0.99, max(0.01, true_p ** 0.5)), 4))  # inflated
    bins = [b for b in calibration_bins(y, p, 5) if b["n"]]
    return {"data": "SYNTHETIC n=2000 overconfident scores, seed=42",
            "ece_10bins": round(expected_calibration_error(y, p), 4),
            "brier": round(brier_score(y, p), 4),
            "bins_5": [{"range": f"{b['lo']:.1f}-{b['hi']:.1f}", "n": b["n"],
                        "mean_pred": round(b["mean_pred"], 3),
                        "rate": round(b["rate"], 3)} for b in bins]}
