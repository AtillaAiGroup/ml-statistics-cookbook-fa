"""راهزنان چنددسته — Multi-armed bandits & regret.

FA: epsilon-greedy و UCB1 در برابر تصادفی؛ پشیمانی تجمعی معیار است.
EN: Epsilon-greedy and UCB1 vs random on Bernoulli arms; cumulative
regret against the best fixed arm is the scoreboard.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

__all__ = ["run_bandit", "demo"]


def run_bandit(arm_probs: Sequence[float], *, policy: str = "ucb1",
               horizon: int = 5000, epsilon: float = 0.1, seed: int = 42) -> dict:
    """Simulate a Bernoulli bandit; return reward, pulls, cumulative regret."""
    probs = [float(p) for p in arm_probs]
    if not probs or any(not 0.0 <= p <= 1.0 for p in probs):
        raise ValueError("arm_probs must be probabilities")
    if policy not in ("ucb1", "epsilon_greedy", "random"):
        raise ValueError("policy must be ucb1/epsilon_greedy/random")
    rng = random.Random(seed)
    k = len(probs)
    pulls = [0] * k
    rewards = [0.0] * k
    total_reward = 0.0
    regret = 0.0
    best = max(probs)
    for t in range(1, horizon + 1):
        if policy == "random" or (policy == "epsilon_greedy" and rng.random() < epsilon):
            arm = rng.randrange(k)
        elif policy == "epsilon_greedy":
            means = [rewards[i] / pulls[i] if pulls[i] else math.inf for i in range(k)]
            arm = max(range(k), key=lambda i: means[i])
        else:  # ucb1: mean + sqrt(2 ln t / pulls); unpulled arms first
            scores = [(rewards[i] / pulls[i] + math.sqrt(2 * math.log(t) / pulls[i]))
                      if pulls[i] else math.inf for i in range(k)]
            arm = max(range(k), key=lambda i: scores[i])
        reward = 1.0 if rng.random() < probs[arm] else 0.0
        pulls[arm] += 1
        rewards[arm] += reward
        total_reward += reward
        regret += best - probs[arm]
    return {"policy": policy, "horizon": horizon, "total_reward": total_reward,
            "cumulative_regret": regret, "pulls": pulls,
            "empirical_means": [rewards[i] / pulls[i] if pulls[i] else None
                                for i in range(k)]}


def demo(seed: int = 42) -> dict:
    """Seeded demo: 4 arms, best is arm 1 (12% vs 8-10%), horizon 5000."""
    probs = [0.10, 0.12, 0.08, 0.09]
    out = {}
    for policy in ("random", "epsilon_greedy", "ucb1"):
        res = run_bandit(probs, policy=policy, horizon=5000, seed=seed)
        out[policy] = {"total_reward": res["total_reward"],
                       "cumulative_regret": round(res["cumulative_regret"], 1),
                       "pulls": res["pulls"]}
    return {"data": "SYNTHETIC Bernoulli arms [0.10, 0.12, 0.08, 0.09], seed=42",
            "results": out,
            "note_fa": "UCB معمولاً کمترین پشیمانی را دارد؛ تصادفی سقف پشیمانی است."}
