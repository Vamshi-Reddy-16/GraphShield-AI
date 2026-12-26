"""Measure cold and warm serving latency for the synthetic GNN suite."""

from __future__ import annotations

import json
import statistics
import time

from backend.core.serving import infer_gnn
from scripts.build_serving_suite import ARCHITECTURES


def main():
    results = {}
    for architecture in ARCHITECTURES:
        model_id = f"synthetic-{architecture}-v1"
        started = time.perf_counter()
        infer_gnn("acct-001", model_id=model_id)
        cold = (time.perf_counter() - started) * 1000
        warm = []
        for _ in range(10):
            started = time.perf_counter()
            infer_gnn("acct-001", model_id=model_id)
            warm.append((time.perf_counter() - started) * 1000)
        ordered = sorted(warm)
        results[model_id] = {
            "cold_ms": cold,
            "warm_p50_ms": statistics.median(warm),
            "warm_p95_ms": ordered[min(len(ordered) - 1, 9)],
            "iterations": len(warm),
        }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
