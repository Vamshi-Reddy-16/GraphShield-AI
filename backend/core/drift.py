"""Bounded distribution diagnostics; drift is a monitoring signal, not concept drift."""

from __future__ import annotations

import math


def psi(reference: list[float], current: list[float], bins: int = 10) -> dict:
    if len(reference) < 10 or len(current) < 10:
        return {"status": "insufficient_data", "psi": None, "reference_count": len(reference), "current_count": len(current)}
    ordered = sorted(reference)
    cutpoints = [ordered[min(len(ordered) - 1, int(len(ordered) * index / bins))] for index in range(1, bins)]
    def bucket(values):
        counts = [0] * bins
        for value in values:
            index = sum(value > point for point in cutpoints)
            counts[min(index, bins - 1)] += 1
        total = len(values)
        return [(count + 0.5) / (total + 0.5 * bins) for count in counts]
    ref = bucket(reference)
    cur = bucket(current)
    value = sum((a - b) * math.log(a / b) for a, b in zip(ref, cur))
    return {"status": "shift_detected" if value >= 0.2 else "stable_reference", "psi": value, "reference_count": len(reference), "current_count": len(current), "interpretation": "feature or score distribution signal; not proof of concept drift"}
