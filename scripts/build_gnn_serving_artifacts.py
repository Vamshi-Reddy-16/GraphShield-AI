"""Train trusted synthetic GNN serving artifacts.

The generated files are ignored because model binaries are reproducible build
outputs.  The JSON manifests are safe contracts; the weights contain only a
PyTorch state dictionary and are loaded with ``weights_only=True``.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from backend.core.config import DATA_DIR, ROOT
from ml.serving_gnn import ServingGraphSAGE, graph_runtime_available, torch

OUT = ROOT / "models"
FEATURE_SCHEMA = [
    "out_count_log1p",
    "in_count_log1p",
    "out_amount_log1p",
    "in_amount_log1p",
    "counterparty_count_log1p",
]


def build_graph(frame: pd.DataFrame, cutoff: str | None = None):
    if cutoff:
        frame = frame[pd.to_datetime(frame.timestamp) <= pd.Timestamp(cutoff)]
    nodes = sorted(set(frame.sender) | set(frame.receiver))
    node_index = {node: idx for idx, node in enumerate(nodes)}
    out_count = frame.groupby("sender").size()
    in_count = frame.groupby("receiver").size()
    out_amount = frame.groupby("sender").amount.sum()
    in_amount = frame.groupby("receiver").amount.sum()
    counterparties: dict[str, set[str]] = {node: set() for node in nodes}
    for row in frame.itertuples(index=False):
        counterparties[row.sender].add(row.receiver)
        counterparties[row.receiver].add(row.sender)
    values = []
    for node in nodes:
        values.append(
            [
                np.log1p(float(out_count.get(node, 0))),
                np.log1p(float(in_count.get(node, 0))),
                np.log1p(float(out_amount.get(node, 0))),
                np.log1p(float(in_amount.get(node, 0))),
                np.log1p(float(len(counterparties[node]))),
            ]
        )
    edges = [[node_index[row.sender], node_index[row.receiver]] for row in frame.itertuples(index=False)]
    # Include reverse message-passing edges while retaining directed semantics
    # in the manifest.  The model sees historical relationships, not future data.
    edges += [[target, source] for source, target in edges]
    labels = []
    for node in nodes:
        known = frame.loc[(frame.sender == node) | (frame.receiver == node), "label"]
        labels.append(int((known == 1).any()))
    return nodes, np.asarray(values, dtype="float32"), np.asarray(edges, dtype="int64").T, np.asarray(labels, dtype="int64")


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_artifact() -> list[Path]:
    if not graph_runtime_available():
        raise RuntimeError("install the optional graph dependencies with make setup-graph")
    fixture = DATA_DIR / "synthetic_ci_fixture.csv"
    if not fixture.exists():
        raise FileNotFoundError("run make data before building GNN serving artifacts")
    frame = pd.read_csv(fixture)
    nodes, raw_x, edge_index, labels = build_graph(frame)
    mean = raw_x.mean(axis=0)
    scale = raw_x.std(axis=0)
    scale[scale == 0] = 1.0
    x = (raw_x - mean) / scale
    device = torch.device("cpu")
    torch.manual_seed(42)
    model = ServingGraphSAGE(len(FEATURE_SCHEMA), hidden_channels=16).to(device)
    features = torch.tensor(x, dtype=torch.float32, device=device)
    edges = torch.tensor(edge_index, dtype=torch.long, device=device)
    target = torch.tensor(labels, dtype=torch.long, device=device)
    weights = torch.tensor([1.0, max(1.0, float((target == 0).sum() / max(1, (target == 1).sum())))])
    epochs = int(os.getenv("GRAPHSHIELD_GNN_SERVING_EPOCHS", "40"))
    if epochs < 1 or epochs > 200:
        raise ValueError("GRAPHSHIELD_GNN_SERVING_EPOCHS must be between 1 and 200")
    thread_limit = os.getenv("GRAPHSHIELD_GNN_THREADS")
    if thread_limit:
        threads = int(thread_limit)
        if threads < 1 or threads > 64:
            raise ValueError("GRAPHSHIELD_GNN_THREADS must be between 1 and 64")
        torch.set_num_threads(threads)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02, weight_decay=1e-4)
    started = time.perf_counter()
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(features, edges), target, weight=weights)
        loss.backward()
        optimizer.step()
    duration = time.perf_counter() - started
    model.eval()
    with torch.no_grad():
        probability = model(features, edges).softmax(dim=1)[:, 1].cpu().tolist()
    model_path = OUT / "synthetic_graphsage_v1.pt"
    manifest_path = OUT / "synthetic_graphsage_v1.json"
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    manifest = {
        "model_id": "synthetic-graphsage-v1",
        "version": "2.0.0",
        "architecture": "GraphSAGE",
        "dataset_id": "synthetic_ci_fixture",
        "task": "synthetic node risk research indicator",
        "feature_schema": FEATURE_SCHEMA,
        "feature_means": mean.tolist(),
        "feature_scales": scale.tolist(),
        "hidden_channels": 16,
        "node_count": len(nodes),
        "edge_count": int(edge_index.shape[1]),
        "node_ids": nodes,
        "graph_contract": {
            "direction": "directed events with reverse message-passing edges",
            "context": "full historical snapshot by default; bounded context is explicitly approximate",
            "cutoff_required": False,
        },
        "training": {
            "seed": 42,
            "device": "cpu",
            "epochs": epochs,
            "training_seconds": duration,
            "known_label_nodes": len(labels),
            "positive_nodes": int(labels.sum()),
        },
        "validation_evidence": {
            "artifact_is_synthetic": True,
            "calibration_status": "uncalibrated",
            "training_probability_range": [float(min(probability)), float(max(probability))],
        },
        "limitations": "Synthetic fixture only; bounded context can differ from full-snapshot scores; not a production detector or legal conclusion.",
    }
    torch.save(model.state_dict(), model_path)
    manifest["artifact_sha256"] = checksum(model_path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return [model_path, manifest_path]


if __name__ == "__main__":
    for path in build_artifact():
        print(path)
