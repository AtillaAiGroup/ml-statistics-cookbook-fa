"""k-means از صفر — k-means from scratch.

FA: مقداردهی k-means++ و تکرار لوید؛ اینرسی در هر گام کاهش می‌یابد.
EN: k-means++ seeding + Lloyd iterations. Inertia (within-cluster
sum of squared distances) is non-increasing — a built-in sanity check.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

__all__ = ["kmeans", "demo"]


def _dist2(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _kmeans_pp(rows: list[list[float]], k: int, rng: random.Random) -> list[list[float]]:
    """k-means++ seeding: next centre with probability ~ distance^2."""
    centres = [rows[rng.randrange(len(rows))][:]]
    while len(centres) < k:
        weights = [min(_dist2(r, c) for c in centres) for r in rows]
        total = sum(weights)
        if total == 0:
            centres.append(rows[rng.randrange(len(rows))][:])
            continue
        pick = rng.random() * total
        acc = 0.0
        for row, w in zip(rows, weights):
            acc += w
            if acc >= pick:
                centres.append(row[:])
                break
    return centres


def kmeans(X: Sequence[Sequence[float]], k: int, *, seed: int = 42,
           max_iter: int = 100) -> dict:
    """Cluster rows into k groups. Returns labels/centroids/inertia history."""
    rows = [list(map(float, r)) for r in X]
    if not rows or not 1 <= k <= len(rows):
        raise ValueError("need 1 <= k <= n")
    rng = random.Random(seed)
    centroids = _kmeans_pp(rows, k, rng)
    labels = [0] * len(rows)
    history: list[float] = []
    for _ in range(max_iter):
        labels = [min(range(k), key=lambda c: _dist2(r, centroids[c])) for r in rows]
        inertia = sum(_dist2(r, centroids[labels[i]]) for i, r in enumerate(rows))
        history.append(inertia)
        new_centroids = []
        for c in range(k):
            members = [rows[i] for i in range(len(rows)) if labels[i] == c]
            if members:
                new_centroids.append(
                    [sum(m[j] for m in members) / len(members)
                     for j in range(len(rows[0]))])
            else:  # empty cluster: restart at a random point
                new_centroids.append(rows[rng.randrange(len(rows))][:])
        if new_centroids == centroids:
            break
        centroids = new_centroids
    sizes = [labels.count(c) for c in range(k)]
    return {"labels": labels, "centroids": centroids, "cluster_sizes": sizes,
            "inertia": history[-1], "inertia_history": history,
            "n_iter": len(history)}


def demo(seed: int = 42) -> dict:
    """Seeded demo: three synthetic blobs in 2D."""
    rng = random.Random(seed)
    centres = [(0.0, 0.0), (6.0, 6.0), (0.0, 7.0)]
    X, truth = [], []
    for label, (cx, cy) in enumerate(centres):
        for _ in range(100):
            X.append([rng.gauss(cx, 0.8), rng.gauss(cy, 0.8)])
            truth.append(label)
    res = kmeans(X, k=3, seed=seed)
    # Purity: majority true label share per found cluster.
    correct = 0
    for c in range(3):
        members = [truth[i] for i in range(len(X)) if res["labels"][i] == c]
        if members:
            correct += max(members.count(v) for v in set(members))
    return {"data": "SYNTHETIC 3 blobs x100 points, seed=42",
            "cluster_sizes": res["cluster_sizes"],
            "centroids": [[round(v, 2) for v in c] for c in res["centroids"]],
            "inertia_first_iter": round(res["inertia_history"][0], 1),
            "inertia_final": round(res["inertia"], 1),
            "n_iter": res["n_iter"],
            "purity_vs_truth": round(correct / len(X), 4)}
