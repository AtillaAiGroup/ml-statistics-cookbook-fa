"""دام‌های مقیاس‌بندی — Feature scaling pitfalls.

FA: استانداردسازی، min-max و مقیاس مقاوم؛ نشت و دادهٔ پرت.
EN: Standard, min-max, and robust scalers with fit/transform
separation — fit on train only, or you leak. Outliers crush min-max;
robust scaling (median/IQR) survives them.
"""

from __future__ import annotations

import random
import statistics
from typing import Sequence

from .._common import quantile

__all__ = ["StandardScaler", "MinMaxScaler", "RobustScaler", "demo"]


class _BaseScaler:
    """Shared fit/transform plumbing for column-wise scalers."""

    def fit(self, X: Sequence[Sequence[float]]) -> "_BaseScaler":
        rows = [list(map(float, r)) for r in X]
        if not rows:
            raise ValueError("empty X")
        self.n_features_ = len(rows[0])
        columns = [[r[j] for r in rows] for j in range(self.n_features_)]
        self.center_, self.scale_ = [], []
        for col in columns:
            center, scale = self._fit_column(col)
            self.center_.append(center)
            self.scale_.append(scale if scale else 1.0)
        return self

    def _fit_column(self, col: list[float]) -> tuple[float, float]:
        raise NotImplementedError

    def transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        return [[(float(v) - self.center_[j]) / self.scale_[j]
                 for j, v in enumerate(row)] for row in X]

    def fit_transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        return self.fit(X).transform(X)


class StandardScaler(_BaseScaler):
    """(x - mean) / population SD. Sensitive to outliers."""

    def _fit_column(self, col: list[float]) -> tuple[float, float]:
        return statistics.fmean(col), statistics.pstdev(col)


class MinMaxScaler(_BaseScaler):
    """(x - min) / (max - min) into [0, 1] on train; test may escape."""

    def _fit_column(self, col: list[float]) -> tuple[float, float]:
        return min(col), max(col) - min(col)


class RobustScaler(_BaseScaler):
    """(x - median) / IQR. Outliers barely move it."""

    def _fit_column(self, col: list[float]) -> tuple[float, float]:
        ordered = sorted(col)
        return statistics.median(col), quantile(ordered, 0.75) - quantile(ordered, 0.25)


def demo(seed: int = 42) -> dict:
    """Seeded demo: leakage shift + outlier crushing min-max vs robust."""
    rng = random.Random(seed)
    train = [[rng.gauss(100, 15)] for _ in range(500)]
    test = [[rng.gauss(115, 15)] for _ in range(200)]  # shifted production
    honest = StandardScaler().fit(train)
    leaky = StandardScaler().fit(train + test)
    honest_mean = statistics.fmean(r[0] for r in honest.transform(test))
    leaky_mean = statistics.fmean(r[0] for r in leaky.transform(test))
    with_outlier = [[v] for v in [rng.gauss(50, 5) for _ in range(99)] + [5000.0]]
    mm = MinMaxScaler().fit(with_outlier)
    rb = RobustScaler().fit(with_outlier)
    typical = [[55.0]]
    return {"data": "SYNTHETIC train N(100,15), shifted test N(115,15), seed=42",
            "test_mean_scaled_honest_fit_on_train": round(honest_mean, 4),
            "test_mean_scaled_leaky_fit_on_all": round(leaky_mean, 4),
            "outlier_demo_value_55": {
                "minmax_with_one_outlier_5000": round(mm.transform(typical)[0][0], 4),
                "robust_with_one_outlier_5000": round(rb.transform(typical)[0][0], 4)},
            "note_fa": "برازش نشتی، جابه‌جایی واقعی آزمون را پنهان می‌کند."}
