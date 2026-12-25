"""Bounded local sparse-graph scalability smoke study."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from graph.scalable import graph_diagnostics, sparse_edge_index

ROOT = Path(__file__).resolve().parents[1]


def run(size: int, chunk_size: int = 4096) -> dict:
    x = torch.randn(size, 8)
    source = np.arange(max(size - 1, 0), dtype=np.int64)
    target = source + 1
    edge_index = sparse_edge_index(source, target, size)
    start = time.perf_counter()
    outputs = []
    for begin in range(0, size, chunk_size):
        outputs.append(x[begin : begin + chunk_size].mean(dim=1, keepdim=True))
    torch.cat(outputs)
    elapsed = time.perf_counter() - start
    diagnostics = graph_diagnostics(x, edge_index, chunk_size=chunk_size)
    result = diagnostics.to_dict()
    result.update({"inference_seconds": elapsed, "seed": 42})
    return result


def main() -> None:
    torch.manual_seed(42)
    results = [run(size) for size in (1_000, 5_000, 20_000)]
    out = ROOT / "reports/scalability_benchmark.json"
    out.write_text(json.dumps({"protocol": "synthetic chain; sparse full-edge index; chunked inference", "results": results}, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
