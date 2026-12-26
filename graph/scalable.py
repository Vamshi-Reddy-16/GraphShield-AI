"""Memory-aware graph utilities used by research and API-facing experiments.

The helpers deliberately keep the core path independent of optional PyG sampling
extensions.  They provide sparse edge tensors, deterministic inference chunks,
and measured resource metadata; they do not claim neighbor-sampled training.
"""

from __future__ import annotations

import os
import resource
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class GraphDiagnostics:
    nodes: int
    edges: int
    feature_width: int
    chunk_size: int
    device: str
    sampling: str
    observed_max_rss_mb: float

    def to_dict(self) -> dict:
        return asdict(self)


def sparse_edge_index(
    sources: Iterable[int],
    targets: Iterable[int],
    node_count: int,
    *,
    deduplicate: bool = False,
):
    """Return a validated ``[2, E]`` torch edge index when torch is installed."""
    if node_count < 0:
        raise ValueError("node_count must be non-negative")
    source = np.asarray(list(sources), dtype=np.int64)
    target = np.asarray(list(targets), dtype=np.int64)
    if source.shape != target.shape:
        raise ValueError("source and target lengths differ")
    if source.size and (source.min() < 0 or target.min() < 0 or source.max() >= node_count or target.max() >= node_count):
        raise ValueError("edge endpoint outside node bounds")
    edges = np.column_stack((source, target))
    if deduplicate and len(edges):
        edges = np.unique(edges, axis=0)
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required to construct a graph edge tensor") from exc
    return torch.as_tensor(edges.T, dtype=torch.long)


def deterministic_chunks(node_count: int, chunk_size: int) -> list[np.ndarray]:
    """Partition node ids without overlap or dropped tail rows."""
    if node_count < 0 or chunk_size <= 0:
        raise ValueError("node_count must be >= 0 and chunk_size must be > 0")
    return [np.arange(start, min(start + chunk_size, node_count), dtype=np.int64) for start in range(0, node_count, chunk_size)]


def chunked_inference(
    predict: Callable[[object], object],
    values,
    *,
    chunk_size: int = 4096,
) -> tuple[object, dict]:
    """Run a predictor over bounded chunks and return concatenated output."""
    node_count = len(values)
    chunks = deterministic_chunks(node_count, chunk_size)
    start = time.perf_counter()
    outputs = [predict(values[idx]) for idx in chunks]
    elapsed = time.perf_counter() - start
    if not outputs:
        raise ValueError("cannot infer an empty graph")
    try:
        import torch

        merged = torch.cat(outputs, dim=0)
    except (ImportError, TypeError):
        merged = np.concatenate([np.asarray(item) for item in outputs], axis=0)
    return merged, {
        "rows": node_count,
        "chunks": len(chunks),
        "chunk_size": chunk_size,
        "seconds": elapsed,
        "ms_per_row": elapsed / node_count * 1000,
    }


def graph_diagnostics(x, edge_index, *, chunk_size: int, device: str = "cpu") -> GraphDiagnostics:
    """Return measured graph dimensions and process RSS, not a memory estimate."""
    if getattr(edge_index, "ndim", None) != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E]")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if os.uname().sysname == "Darwin":
        rss /= 1024 * 1024
    else:
        rss /= 1024
    return GraphDiagnostics(
        nodes=len(x),
        edges=int(edge_index.shape[1]),
        feature_width=int(x.shape[1]),
        chunk_size=chunk_size,
        device=device,
        sampling="not_used; full sparse edge index",
        observed_max_rss_mb=float(rss),
    )
