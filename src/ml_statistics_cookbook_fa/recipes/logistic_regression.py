"""رگرسیون لجستیک از صفر — Logistic regression from scratch.

FA: گرادیان نزولی دسته‌ای روی log-loss با استانداردسازی و L2.
EN: Full-batch gradient descent on log-loss with internal
standardisation and L2 penalty. p = sigmoid(w.x + b); the gradient
is X^T(p - y)/n — derived, not imported.
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Sequence

from .._common import sigmoid

__all__ = ["LogisticRegressionScratch", "log_loss", "demo"]


def log_loss(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    """Mean negative log-likelihood; punishes confident errors heavily."""
    eps = 1e-15
    return -statistics.fmean(
        y * math.log(min(max(p, eps), 1 - eps))
        + (1 - y) * math.log(min(max(1 - p, eps), 1 - eps))
        for y, p in zip(y_true, y_prob))


class LogisticRegressionScratch:
    """Binary logistic regression, gradient descent, stdlib only."""

    def __init__(self, *, learning_rate: float = 0.5, epochs: int = 500,
                 l2: float = 1e-3) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "LogisticRegressionScratch":
        rows = [list(map(float, r)) for r in X]
        labels = [int(v) for v in y]
        if not rows or len(rows) != len(labels):
            raise ValueError("X/y length mismatch")
        n, d = len(rows), len(rows[0])
        self.mean_ = [statistics.fmean(r[j] for r in rows) for j in range(d)]
        self.scale_ = [statistics.pstdev([r[j] for r in rows]) or 1.0 for j in range(d)]
        Z = [[(r[j] - self.mean_[j]) / self.scale_[j] for j in range(d)] for r in rows]
        w = [0.0] * d
        b = 0.0
        self.loss_history_ = []
        for _ in range(self.epochs):
            grad_w = [0.0] * d
            grad_b = 0.0
            for z, label in zip(Z, labels):
                p = sigmoid(sum(wj * zj for wj, zj in zip(w, z)) + b)
                err = p - label
                for j in range(d):
                    grad_w[j] += err * z[j]
                grad_b += err
            for j in range(d):
                w[j] -= self.learning_rate * (grad_w[j] / n + self.l2 * w[j])
            b -= self.learning_rate * grad_b / n
            self.loss_history_.append(
                log_loss(labels, [sigmoid(sum(wj * zj for wj, zj in zip(w, z)) + b)
                                  for z in Z]))
        self.coef_, self.intercept_ = w, b
        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[float]:
        out = []
        for row in X:
            z = [(float(v) - self.mean_[j]) / self.scale_[j]
                  for j, v in enumerate(row)]
            out.append(sigmoid(sum(w * zj for w, zj in zip(self.coef_, z))
                               + self.intercept_))
        return out

    def predict(self, X: Sequence[Sequence[float]], threshold: float = 0.5) -> list[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]


def demo(seed: int = 42) -> dict:
    """Seeded demo: two Gaussian classes, train/test split by index parity."""
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(600):
        label = rng.randrange(2)
        centre = 1.2 if label else -1.2
        X.append([rng.gauss(centre, 1.0), rng.gauss(centre * 0.6, 1.0),
                  rng.gauss(0, 1.0)])  # x2 is noise
        y.append(label)
    X_train, y_train = X[::2], y[::2]
    X_test, y_test = X[1::2], y[1::2]
    model = LogisticRegressionScratch().fit(X_train, y_train)
    probs = model.predict_proba(X_test)
    accuracy = statistics.fmean(
        int(p == t) for p, t in zip(model.predict(X_test), y_test))
    return {"data": "SYNTHETIC 2 Gaussians + 1 noise feature, n=600, seed=42",
            "coefficients_standardised": [round(v, 4) for v in model.coef_],
            "train_log_loss_first_epoch": round(model.loss_history_[0], 4),
            "train_log_loss_final": round(model.loss_history_[-1], 4),
            "test_accuracy": round(accuracy, 4),
            "test_log_loss": round(log_loss(y_test, probs), 4)}
