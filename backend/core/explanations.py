"""Bounded model-specific explanations for serving-capable synthetic GNNs."""

from __future__ import annotations

import time
from threading import Lock

import numpy as np

from backend.core.serving import (
    ArtifactError,
    _gnn_paths,
    load_frame_for_gnn,
    load_gnn_manifest,
)
from ml.serving_gnn import create_serving_model, graph_runtime_available, torch
from scripts.build_gnn_serving_artifacts import FEATURE_SCHEMA, build_graph
from scripts.build_serving_suite import ARCHITECTURES, edge_features

_CACHE: dict[tuple, dict] = {}
_LOCK = Lock()


def _load_model(manifest, weights_path):
    model = create_serving_model(
        manifest["architecture"],
        len(FEATURE_SCHEMA),
        manifest["hidden_channels"],
        degree_histogram=manifest.get("degree_histogram"),
    )
    try:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    except (RuntimeError, OSError, EOFError, TypeError) as exc:
        raise ArtifactError(f"GNN explanation artifact could not be loaded safely: {type(exc).__name__}") from exc
    model.eval()
    return model


def explain_gnn(node_id: str, cutoff: str | None = None, epochs: int = 10, model_id: str = "synthetic-graphsage-v1") -> dict:
    """Run GNNExplainer on a bounded synthetic graph and cache the result."""
    if not graph_runtime_available():
        raise ArtifactError("GNN explanation runtime unavailable")
    if epochs < 1 or epochs > 30:
        raise ArtifactError("explanation epochs must be between 1 and 30")
    if model_id not in {f"synthetic-{architecture}-v1" for architecture in ARCHITECTURES}:
        raise ArtifactError("requested explanation model is unavailable")
    manifest = load_gnn_manifest(model_id)
    _manifest_path, weights_path = _gnn_paths(model_id)
    key = (manifest["version"], manifest["artifact_sha256"], manifest["dataset_id"], cutoff, node_id, epochs)
    with _LOCK:
        if key in _CACHE:
            cached = dict(_CACHE[key])
            cached["cache_hit"] = True
            return cached
    started = time.perf_counter()
    frame = load_frame_for_gnn()
    nodes, raw_x, edge_index, _labels = build_graph(frame, cutoff=cutoff)
    if node_id not in nodes:
        raise ArtifactError("node not found in compatible graph snapshot")
    position = {node: idx for idx, node in enumerate(nodes)}
    target = position[node_id]
    mean = np.asarray(manifest["feature_means"], dtype="float32")
    scale = np.asarray(manifest["feature_scales"], dtype="float32")
    x = torch.tensor((raw_x - mean) / scale, dtype=torch.float32)
    edges = torch.tensor(edge_index, dtype=torch.long)
    model = _load_model(manifest, weights_path)
    try:
        from torch_geometric.explain import Explainer, GNNExplainer

        explainer = Explainer(
            model=model,
            algorithm=GNNExplainer(epochs=epochs),
            explanation_type="model",
            node_mask_type="attributes",
            edge_mask_type="object",
            model_config={
                "mode": "multiclass_classification",
                "task_level": "node",
                "return_type": "raw",
            },
        )
        if manifest["architecture"].lower() == "transformerconv":
            explanation = explainer(x, edges, edge_attr=torch.tensor(edge_features(frame), dtype=torch.float32), index=target)
        else:
            explanation = explainer(x, edges, index=target)
    except (RuntimeError, ValueError, ImportError) as exc:
        raise ArtifactError(f"GNNExplainer execution failed: {type(exc).__name__}") from exc
    feature_mask = explanation.node_mask[target].detach().abs().tolist()
    edge_mask = explanation.edge_mask.detach().abs().tolist()
    ranked_features = sorted(
        ({"feature": name, "importance": float(value)} for name, value in zip(FEATURE_SCHEMA, feature_mask)),
        key=lambda item: item["importance"],
        reverse=True,
    )
    ranked_edges = []
    for index, importance in enumerate(edge_mask):
        source, destination = edge_index[:, index].tolist()
        ranked_edges.append({"source": nodes[source], "target": nodes[destination], "importance": float(importance)})
    ranked_edges.sort(key=lambda item: item["importance"], reverse=True)
    result = {
        "model_id": manifest["model_id"],
        "model_version": manifest["version"],
        "node_id": node_id,
        "dataset_id": manifest["dataset_id"],
        "observation_cutoff": cutoff,
        "method": "GNNExplainer",
        "explanation_runtime_ms": (time.perf_counter() - started) * 1000,
        "feature_contributions": ranked_features,
        "relevant_edges": ranked_edges[:20],
        "relevant_nodes": sorted({item["source"] for item in ranked_edges[:20]} | {item["target"] for item in ranked_edges[:20]}),
        "fidelity": {"status": "not_estimated", "reason": "bounded explanation fixture does not claim causal fidelity"},
        "cache_hit": False,
        "limitations": "Attributions describe model behavior on a synthetic graph; they do not establish causation or criminal intent.",
    }
    with _LOCK:
        _CACHE[key] = result
    return result

