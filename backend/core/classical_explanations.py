"""Actual SHAP explanations for the trusted synthetic logistic artifact."""

from __future__ import annotations

import time

import numpy as np

from backend.core.config import DATA_DIR
from backend.core.serving import ARTIFACT, ArtifactError, feature_frame, load_artifact


def explain_logistic(transaction_id: str) -> dict:
    started = time.perf_counter()
    try:
        import shap
        from sklearn.linear_model import LogisticRegression
    except ImportError as exc:
        raise ArtifactError("SHAP explanation dependency unavailable") from exc
    artifact = load_artifact()
    if artifact["model_id"] != "synthetic-logistic-v1":
        raise ArtifactError("requested classical model is unavailable for SHAP")
    frame = __import__("pandas").read_csv(DATA_DIR / "synthetic_ci_fixture.csv")
    rows = frame[frame.transaction_id == transaction_id]
    if rows.empty:
        raise ArtifactError("transaction not found in compatible synthetic dataset")
    features = feature_frame(frame)
    scaled = (features.to_numpy(dtype="float64") - np.asarray(artifact["means"])) / np.asarray(artifact["scales"])
    target_index = rows.index[0]
    model = LogisticRegression()
    model.classes_ = np.asarray([0, 1])
    model.coef_ = np.asarray([artifact["coefficients"]], dtype="float64")
    model.intercept_ = np.asarray([artifact["intercept"]], dtype="float64")
    model.n_features_in_ = scaled.shape[1]
    explainer = shap.LinearExplainer(model, scaled)
    values = explainer.shap_values(scaled[target_index : target_index + 1])
    if isinstance(values, list):
        values = values[0]
    contributions = [{"feature": name, "importance": float(value)} for name, value in zip(artifact["feature_schema"], np.asarray(values)[0])]
    contributions.sort(key=lambda item: abs(item["importance"]), reverse=True)
    return {
        "model_id": artifact["model_id"],
        "model_version": artifact["version"],
        "transaction_id": transaction_id,
        "dataset_id": artifact["dataset_id"],
        "method": "SHAP LinearExplainer",
        "explanation_runtime_ms": (time.perf_counter() - started) * 1000,
        "feature_contributions": contributions,
        "limitations": "SHAP explains the trusted synthetic logistic artifact; attribution is not causation or proof of wrongdoing.",
        "artifact_reference": ARTIFACT.name,
    }
