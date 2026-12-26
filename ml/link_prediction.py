"""Temporal link-prediction research on the permitted synthetic fixture."""

from __future__ import annotations

import json
import time
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/link_prediction_synthetic.json"


def run() -> dict:
    rng = np.random.default_rng(42)
    graph = nx.gnp_random_graph(120, 0.06, seed=42, directed=False)
    edges = list(graph.edges())
    rng.shuffle(edges)
    cutoff = int(len(edges) * 0.8)
    train = edges[:cutoff]
    test = edges[cutoff:]
    train_graph = nx.Graph()
    train_graph.add_nodes_from(graph.nodes)
    train_graph.add_edges_from(train)
    existing = {tuple(sorted(edge)) for edge in edges}
    negatives = []
    while len(negatives) < len(test):
        edge = tuple(sorted(rng.integers(0, 120, 2)))
        if edge[0] != edge[1] and edge not in existing and edge not in negatives:
            negatives.append(edge)
    candidates = test + negatives
    labels = np.r_[np.ones(len(test)), np.zeros(len(negatives))]
    started = time.perf_counter()
    scores = []
    for u, v in candidates:
        score = next((value for a, b, value in nx.adamic_adar_index(train_graph, [(u, v)])), 0.0)
        scores.append(score)
    elapsed = time.perf_counter() - started
    result = {"dataset": "synthetic_ci_fixture", "task": "historical_link_prediction", "train_edges": len(train), "test_positive_edges": len(test), "test_negative_edges": len(negatives), "protocol": "positive edges are chronological holdout; negatives are sampled non-edges; unknown relationships are not treated as confirmed absent", "architecture": "Adamic-Adar baseline", "roc_auc": float(roc_auc_score(labels, scores)), "average_precision": float(average_precision_score(labels, scores)), "inference_seconds": elapsed, "limitations": "Research-only representation benchmark; not a recommendation system and not a fraud forecast."}
    REPORT.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
