"""پارادوکس سیمپسون — Simpson's paradox (correlation vs causation).

FA: درمان A در هر زیرگروه بهتر، در مجموع بدتر؛ مخدوش‌گر نتیجه را برمی‌گرداند.
EN: Treatment A wins in every subgroup yet loses pooled — the classic
kidney-stone table (Charig et al., 1986). Aggregating over a
confounder reverses the sign; pooled association is not causation.
"""

from __future__ import annotations

__all__ = ["simpson_table", "pooled_vs_within", "demo"]


def simpson_table() -> dict:
    """Classic kidney-stone counts: {subgroup: {arm: (success, total)}}."""
    return {
        "small_stones": {"A": (81, 87), "B": (234, 270)},
        "large_stones": {"A": (192, 263), "B": (55, 80)},
    }


def pooled_vs_within(table: dict) -> dict:
    """Success rates per subgroup and pooled, for arms A and B."""
    within = {}
    totals = {"A": [0, 0], "B": [0, 0]}
    for subgroup, arms in table.items():
        within[subgroup] = {}
        for arm, (success, total) in arms.items():
            within[subgroup][arm] = success / total
            totals[arm][0] += success
            totals[arm][1] += total
        within[subgroup]["better"] = "A" if within[subgroup]["A"] > within[subgroup]["B"] else "B"
    pooled = {arm: s / t for arm, (s, t) in totals.items()}
    pooled["better"] = "A" if pooled["A"] > pooled["B"] else "B"
    return {"within_subgroups": within, "pooled": pooled,
            "paradox": all(v["better"] == "A" for v in within.values())
                       and pooled["better"] == "B"}


def demo(seed: int = 42) -> dict:
    """Deterministic demo on the classic kidney-stone table."""
    res = pooled_vs_within(simpson_table())
    def fmt(d: dict) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}
    return {"data": "Classic kidney-stone table (Charig et al. 1986), counts in module",
            "within_subgroups": {k: fmt(v) for k, v in res["within_subgroups"].items()},
            "pooled": fmt(res["pooled"]),
            "paradox_present": res["paradox"],
            "note_fa": "A موارد سخت‌تر (سنگ بزرگ) بیشتری گرفته؛ تجمیع، این را پنهان می‌کند."}
