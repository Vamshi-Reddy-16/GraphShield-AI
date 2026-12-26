"""Build the trusted synthetic demonstration inference artifact.

The artifact is a JSON coefficient bundle rather than an executable pickle.
It is trained only on the deterministic synthetic fixture and is safe to
recreate locally or during container build.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "models/synthetic_logistic_v1.json"


def feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    sender_degree = frame.groupby("sender")["transaction_id"].transform("count")
    receiver_degree = frame.groupby("receiver")["transaction_id"].transform("count")
    return pd.DataFrame(
        {
            "amount_log1p": np.log1p(frame.amount.astype(float)),
            "sender_degree_log1p": np.log1p(sender_degree.astype(float)),
            "receiver_degree_log1p": np.log1p(receiver_degree.astype(float)),
        }
    )


def build_artifact() -> Path:
    fixture = ROOT / "data/synthetic_ci_fixture.csv"
    if not fixture.exists():
        raise FileNotFoundError("run make data before building serving artifacts")
    frame = pd.read_csv(fixture)
    known = frame[frame.label.isin([0, 1])].copy()
    features = feature_frame(known)
    scaler = StandardScaler().fit(features)
    model = LogisticRegression(class_weight="balanced", max_iter=300, random_state=42)
    model.fit(scaler.transform(features), known.label.astype(int))
    payload = {
        "model_id": "synthetic-logistic-v1",
        "version": "1.0.0",
        "dataset_id": "synthetic_ci_fixture",
        "task": "synthetic transaction risk research indicator",
        "feature_schema": list(features.columns),
        "means": scaler.mean_.tolist(),
        "scales": scaler.scale_.tolist(),
        "coefficients": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "calibration_status": "uncalibrated",
        "limitations": "Synthetic fixture only; not a production fraud detector or legal conclusion.",
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["artifact_sha256"] = hashlib.sha256(canonical).hexdigest()
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT.write_text(json.dumps(payload, indent=2) + "\n")
    return ARTIFACT


if __name__ == "__main__":
    print(build_artifact())
