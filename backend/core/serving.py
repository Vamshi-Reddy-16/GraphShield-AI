"""Trusted JSON artifact loading and synthetic inference."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import pandas as pd

from backend.core.config import DATA_DIR, ROOT
from scripts.build_serving_artifacts import feature_frame

ARTIFACT = ROOT / "models/synthetic_logistic_v1.json"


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
