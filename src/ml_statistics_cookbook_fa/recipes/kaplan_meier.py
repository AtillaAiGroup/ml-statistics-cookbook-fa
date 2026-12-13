"""بقای کاپلان–مایر — Kaplan-Meier survival estimator.

FA: منحنی بقای پله‌ای با سانسور، میانهٔ بقا و خطای گرین‌وود.
EN: Stepwise survival curve under right-censoring:
S(t) = prod_{t_i <= t} (1 - d_i / n_i), Greenwood variance.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

__all__ = ["kaplan_meier", "median_survival", "survival_at", "demo"]


def kaplan_meier(times: Sequence[float], events: Sequence[int]) -> list[dict]:
    """KM curve points at each distinct event time.

    ``events``: 1 = event observed, 0 = right-censored at ``times``.
    Each point: time, at_risk, events, censored, survival, greenwood_se.
    """
    if len(times) != len(events) or not times:
        raise ValueError("times/events length mismatch")
    pairs = sorted(zip((float(t) for t in times), (int(e) for e in events)))
    curve = []
    survival = 1.0
    greenwood_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        t = pairs[i][0]
        at_risk = n - i
        d = c = 0
        while i < n and pairs[i][0] == t:
            if pairs[i][1]:
                d += 1
            else:
                c += 1
            i += 1
        if d:
            survival *= 1 - d / at_risk
            if at_risk > d:
                greenwood_sum += d / (at_risk * (at_risk - d))
            curve.append({"time": t, "at_risk": at_risk, "events": d,
                          "censored": c, "survival": survival,
                          "greenwood_se": survival * math.sqrt(greenwood_sum)})
    return curve


def survival_at(curve: list[dict], t: float) -> float:
    """Step-function survival probability at time t."""
    s = 1.0
    for point in curve:
        if point["time"] <= t:
            s = point["survival"]
        else:
            break
    return s


def median_survival(curve: list[dict]) -> float | None:
    """First time survival drops to <= 0.5, or None if never."""
    for point in curve:
        if point["survival"] <= 0.5:
            return point["time"]
    return None


def demo(seed: int = 42) -> dict:
    """Seeded demo: exponential lifetimes, administrative censoring at 24."""
    rng = random.Random(seed)
    times, events = [], []
    for _ in range(300):
        lifetime = rng.expovariate(1 / 18.0)  # mean 18 months
        if lifetime <= 24:
            times.append(round(lifetime, 2)); events.append(1)
        else:
            times.append(24.0); events.append(0)
    curve = kaplan_meier(times, events)
    return {"data": "SYNTHETIC exponential mean 18mo, censored at 24mo, n=300, seed=42",
            "events_observed": sum(events), "censored": len(events) - sum(events),
            "survival_at_6mo": round(survival_at(curve, 6), 4),
            "survival_at_12mo": round(survival_at(curve, 12), 4),
            "survival_at_24mo": round(survival_at(curve, 24), 4),
            "median_survival_months": median_survival(curve),
            "true_median_months": round(18 * math.log(2), 2)}
