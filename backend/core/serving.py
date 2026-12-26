"""Trusted JSON artifact loading and synthetic inference."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from backend.core.config import DATA_DIR, ROOT
from ml.serving_gnn import create_serving_model, graph_runtime_available, torch
from scripts.build_gnn_serving_artifacts import FEATURE_SCHEMA, build_graph
from scripts.build_serving_artifacts import feature_frame
from scripts.build_serving_suite import ARCHITECTURES, edge_features

ARTIFACT = ROOT / "models/synthetic_logistic_v1.json"
GNN_MANIFEST = ROOT / "models/synthetic_graphsage_v1.json"
GNN_WEIGHTS = ROOT / "models/synthetic_graphsage_v1.pt"


class ArtifactError(ValueError):
    pass


def load_artifact(path: Path = ARTIFACT) -> dict:
    if not path.exists():
        raise ArtifactError("serving artifact unavailable; run make build-artifacts")
    payload = json.loads(path.read_text())
    digest_payload = {key: value for key, value in payload.items() if key != "artifact_sha256"}
    canonical = json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode()
    actual = hashlib.sha256(canonical).hexdigest()
    if payload.get("artifact_sha256") != actual:
        raise ArtifactError("serving artifact checksum mismatch")
    required = {"model_id", "version", "dataset_id", "feature_schema", "means", "scales", "coefficients", "intercept"}
    if not required.issubset(payload):
        raise ArtifactError("serving artifact schema is incomplete")
    return payload


def artifact_health() -> dict:
    try:
        artifact = load_artifact()
        return {"available": True, "model_id": artifact["model_id"], "version": artifact["version"], "checksum": artifact["artifact_sha256"]}
    except (ArtifactError, json.JSONDecodeError) as exc:
        return {"available": False, "reason": str(exc)}


def _row_features(row: pd.DataFrame) -> list[float]:
    return feature_frame(row).iloc[0].tolist()


def infer(transaction_id: str) -> dict:
    artifact = load_artifact()
    fixture = DATA_DIR / "synthetic_ci_fixture.csv"
    if not fixture.exists():
        raise ArtifactError("synthetic fixture unavailable")
    frame = pd.read_csv(fixture)
    rows = frame[frame.transaction_id == transaction_id]
    if rows.empty:
        raise ArtifactError("transaction not found in compatible synthetic dataset")
    values = _row_features(rows)
    if len(values) != len(artifact["feature_schema"]):
        raise ArtifactError("incompatible feature schema")
    scaled = [(value - mean) / scale for value, mean, scale in zip(values, artifact["means"], artifact["scales"])]
    margin = artifact["intercept"] + sum(weight * value for weight, value in zip(artifact["coefficients"], scaled))
    probability = 1 / (1 + math.exp(-max(-60, min(60, margin))))
    return {
        "model_id": artifact["model_id"],
        "model_version": artifact["version"],
        "dataset_id": artifact["dataset_id"],
        "transaction_id": transaction_id,
        "risk_score": probability,
        "calibration_status": artifact["calibration_status"],
        "artifact_sha256": artifact["artifact_sha256"],
        "evidence": {"feature_schema": artifact["feature_schema"], "feature_values": values},
        "limitations": artifact["limitations"],
    }


def timed_infer(transaction_id: str) -> dict:
    start = time.perf_counter()
    result = infer(transaction_id)
    result["inference_ms"] = (time.perf_counter() - start) * 1000
    return result


def _gnn_paths(model_id: str):
    if model_id not in {f"synthetic-{name}-v1" for name in ARCHITECTURES}:
        raise ArtifactError("requested graph model is not registered")
    return ROOT / f"models/{model_id}.json", ROOT / f"models/{model_id}.pt"


def load_gnn_manifest(model_id: str = "synthetic-graphsage-v1") -> dict:
    if not graph_runtime_available():
        raise ArtifactError("GNN runtime unavailable; install the optional graph dependencies")
    manifest_path, weights_path = _gnn_paths(model_id)
    if not manifest_path.exists() or not weights_path.exists():
        raise ArtifactError(f"{model_id} serving artifact unavailable; run make train-serving-suite")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("artifact_sha256") != hashlib.sha256(weights_path.read_bytes()).hexdigest():
        raise ArtifactError(f"{model_id} serving artifact checksum mismatch")
    if manifest.get("feature_schema") != FEATURE_SCHEMA:
        raise ArtifactError("GraphSAGE serving feature schema is incompatible")
    return manifest


def gnn_artifact_health(model_id: str = "synthetic-graphsage-v1") -> dict:
    try:
        manifest = load_gnn_manifest(model_id)
        return {
            "available": True,
            "model_id": manifest["model_id"],
            "version": manifest["version"],
            "architecture": manifest["architecture"],
            "checksum": manifest["artifact_sha256"],
            "context_contract": manifest["graph_contract"],
        }
    except (ArtifactError, json.JSONDecodeError) as exc:
        return {"available": False, "reason": str(exc)}


def infer_gnn(node_id: str, cutoff: str | None = None, depth: int | None = None, limit: int = 50, model_id: str = "synthetic-graphsage-v1") -> dict:
    started = time.perf_counter()
    manifest = load_gnn_manifest(model_id)
    _manifest_path, weights_path = _gnn_paths(model_id)
    frame = load_frame_for_gnn()
    frame_for_edges = frame if cutoff is None else frame[frame.timestamp <= pd.Timestamp(cutoff)]
    nodes, raw_x, edge_index, _labels = build_graph(frame, cutoff=cutoff)
    if node_id not in nodes:
        raise ArtifactError("node not found in compatible graph snapshot")
    node_position = {node: idx for idx, node in enumerate(nodes)}
    selected = node_position[node_id]
    context_mode = "full_snapshot"
    context_nodes = list(range(len(nodes)))
    if depth is not None:
        adjacency: dict[int, set[int]] = {idx: set() for idx in range(len(nodes))}
        for source, target in edge_index.T.tolist():
            adjacency[source].add(target)
            adjacency[target].add(source)
        frontier = {selected}
        visited = {selected}
        for _ in range(depth):
            frontier = {neighbor for item in frontier for neighbor in adjacency[item]} - visited
            visited.update(frontier)
        context_nodes = sorted(visited)[:limit]
        context_mode = "bounded_subgraph_approximation"
        local_index = {old: new for new, old in enumerate(context_nodes)}
        edge_index = np.asarray(
            [
                [local_index[source], local_index[target]]
                for source, target in edge_index.T.tolist()
                if source in local_index and target in local_index
            ],
            dtype="int64",
        ).T
        if edge_index.size == 0:
            edge_index = np.empty((2, 0), dtype="int64")
        selected = local_index[selected]
    mean = np.asarray(manifest["feature_means"], dtype="float32")
    scale = np.asarray(manifest["feature_scales"], dtype="float32")
    features = (raw_x - mean) / scale
    if context_mode == "full_snapshot":
        context_features = features
    else:
        context_features = features[context_nodes]
    model = create_serving_model(
        manifest["architecture"],
        len(FEATURE_SCHEMA),
        manifest["hidden_channels"],
        degree_histogram=manifest.get("degree_histogram"),
    )
    edge_attrs = torch.tensor(edge_features(frame_for_edges), dtype=torch.float32)
    if context_mode == "bounded_subgraph_approximation":
        edge_attrs = edge_attrs[: edge_index.shape[1]]
    try:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    except (RuntimeError, OSError, EOFError, TypeError) as exc:
        raise ArtifactError(f"GraphSAGE artifact could not be loaded safely: {type(exc).__name__}") from exc
    model.eval()
    with torch.no_grad():
        model_edges = torch.tensor(edge_index, dtype=torch.long)
        if manifest["architecture"].lower() == "transformerconv":
            logits = model(torch.tensor(context_features, dtype=torch.float32), model_edges, edge_attrs)
        else:
            logits = model(torch.tensor(context_features, dtype=torch.float32), model_edges)
        score = float(logits.softmax(dim=1)[selected, 1].item())
    return {
        "model_id": manifest["model_id"],
        "model_version": manifest["version"],
        "dataset_id": manifest["dataset_id"],
        "node_id": node_id,
        "observation_cutoff": cutoff,
        "risk_score": score,
        "calibration_status": manifest["validation_evidence"]["calibration_status"],
        "inference_ms": (time.perf_counter() - started) * 1000,
        "graph_context": {
            "mode": context_mode,
            "nodes_scored": len(context_nodes),
            "edges_used": int(edge_index.shape[1]),
            "full_snapshot_nodes": len(nodes),
            "depth": depth,
            "limit": limit,
        },
        "evidence": {"feature_schema": FEATURE_SCHEMA, "artifact_sha256": manifest["artifact_sha256"]},
        "limitations": manifest["limitations"],
    }


def load_frame_for_gnn() -> pd.DataFrame:
    fixture = DATA_DIR / "synthetic_ci_fixture.csv"
    if not fixture.exists():
        raise ArtifactError("synthetic fixture unavailable")
    return pd.read_csv(fixture, parse_dates=["timestamp"])
