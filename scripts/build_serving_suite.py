"""Train the complete synthetic multi-architecture serving suite."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from backend.core.config import DATA_DIR, ROOT
from ml.serving_gnn import create_serving_model, graph_runtime_available, torch

try:
    from scripts.build_gnn_serving_artifacts import FEATURE_SCHEMA, build_graph
except ModuleNotFoundError:  # direct ``python scripts/build_serving_suite.py`` execution
    from build_gnn_serving_artifacts import FEATURE_SCHEMA, build_graph


OUT = ROOT / "models"
ARCHITECTURES = ("gcn", "graphsage", "gatv2", "pna", "transformerconv")


def edge_features(frame: pd.DataFrame) -> np.ndarray:
    amounts = np.log1p(frame.amount.astype(float).to_numpy()).astype("float32")
    values = np.concatenate([amounts, amounts])
    return values.reshape(-1, 1)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_one(architecture: str, frame: pd.DataFrame) -> tuple[Path, Path]:
    nodes, raw_x, edge_index, labels = build_graph(frame)
    edge_attr = edge_features(frame)
    mean = raw_x.mean(axis=0)
    scale = raw_x.std(axis=0)
    scale[scale == 0] = 1.0
    x = (raw_x - mean) / scale
    degree = np.bincount(edge_index[1], minlength=len(nodes))
    degree_histogram = np.bincount(degree, minlength=int(degree.max()) + 1).tolist()
    torch.manual_seed(42)
    model = create_serving_model(
        architecture,
        len(FEATURE_SCHEMA),
        16,
        degree_histogram=degree_histogram,
    )
    features = torch.tensor(x, dtype=torch.float32)
    edges = torch.tensor(edge_index, dtype=torch.long)
    attrs = torch.tensor(edge_attr, dtype=torch.float32)
    target = torch.tensor(labels, dtype=torch.long)
    weight = torch.tensor([1.0, max(1.0, float((target == 0).sum() / max(1, (target == 1).sum())))])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02, weight_decay=1e-4)
    started = time.perf_counter()
    model.train()
    for _ in range(30):
        optimizer.zero_grad()
        if architecture == "transformerconv":
            logits = model(features, edges, attrs)
        else:
            logits = model(features, edges)
        loss = torch.nn.functional.cross_entropy(logits, target, weight=weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    duration = time.perf_counter() - started
    model.eval()
    with torch.no_grad():
        if architecture == "transformerconv":
            probabilities = model(features, edges, attrs).softmax(dim=1)[:, 1].tolist()
        else:
            probabilities = model(features, edges).softmax(dim=1)[:, 1].tolist()
    model_id = f"synthetic-{architecture}-v1"
    model_path = OUT / f"{model_id}.pt"
    manifest_path = OUT / f"{model_id}.json"
    torch.save(model.state_dict(), model_path)
    graph_fingerprint = hashlib.sha256(
        json.dumps({"nodes": nodes, "edges": edge_index.T.tolist()}, sort_keys=True).encode()
    ).hexdigest()
    manifest = {
        "model_id": model_id,
        "version": "2.0.0",
        "architecture": architecture,
        "dataset_id": "synthetic_ci_fixture",
        "task": "synthetic node risk research indicator",
        "feature_schema": FEATURE_SCHEMA,
        "feature_means": mean.tolist(),
        "feature_scales": scale.tolist(),
        "hidden_channels": 16,
        "node_count": len(nodes),
        "edge_count": int(edge_index.shape[1]),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "node_ids": nodes,
        "graph_fingerprint": graph_fingerprint,
        "edge_feature_schema": ["amount_log1p"] if architecture == "transformerconv" else [],
        "degree_histogram": degree_histogram if architecture == "pna" else None,
        "architecture_config": {
            "attention_heads": 2 if architecture in {"gatv2", "transformerconv"} else None,
            "aggregators": ["mean", "min", "max", "std"] if architecture == "pna" else None,
            "scalers": ["identity", "amplification", "attenuation"] if architecture == "pna" else None,
        },
        "graph_contract": {
            "direction": "directed events with reverse message-passing edges",
            "context": "full historical snapshot by default; bounded context is explicitly approximate",
            "edge_features": architecture == "transformerconv",
        },
        "training": {"seed": 42, "device": "cpu", "epochs": 30, "training_seconds": duration},
        "validation_evidence": {
            "artifact_is_synthetic": True,
            "calibration_status": "uncalibrated",
            "training_probability_range": [float(min(probabilities)), float(max(probabilities))],
        },
        "limitations": "Synthetic fixture only; bounded context can differ from full-snapshot scores; not a production detector or legal conclusion.",
    }
    manifest["artifact_sha256"] = sha256(model_path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return model_path, manifest_path


def build_suite() -> list[Path]:
    if not graph_runtime_available():
        raise RuntimeError("install optional graph dependencies with make setup-graph")
    fixture = DATA_DIR / "synthetic_ci_fixture.csv"
    if not fixture.exists():
        raise FileNotFoundError("run make data before building serving suite")
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(fixture, parse_dates=["timestamp"])
    outputs = []
    for architecture in ARCHITECTURES:
        outputs.extend(train_one(architecture, frame))
    return outputs


if __name__ == "__main__":
    for path in build_suite():
        print(path)
