"""Measured offline classical benchmark with chronological split."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from graph.temporal import chronological_split, graph_features


def _metrics(model, x, y, latency):
    pred = model.predict(x)
    score = model.predict_proba(x)[:, 1] if hasattr(model, "predict_proba") else pred
    return {
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "fraud_f1": float(f1_score(y, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)) if len(np.unique(y)) > 1 else None,
        "mcc": float(matthews_corrcoef(y, pred)),
        "inference_ms": latency,
    }


def run_benchmark(frame: pd.DataFrame, report_path: Path):
    known = frame[frame.label.isin([0, 1])].copy()
    gf = graph_features(known)
    known = known.merge(gf, on="transaction_id", how="left")
    train, valid, test = chronological_split(known)
    features = [
        "amount",
        "sender_prior_count",
        "receiver_prior_count",
        "sender_velocity_24h",
        "receiver_velocity_24h",
    ]
    xtr, xt = train[features], test[features]
    ytr, yt = train.label.astype(int), test.label.astype(int)
    models = {
        "dummy": DummyClassifier(strategy="prior", random_state=42),
        "logistic_regression": make_pipeline(
            SimpleImputer(),
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=500, random_state=42),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(),
            RandomForestClassifier(
                n_estimators=120, class_weight="balanced", random_state=42, n_jobs=1
            ),
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=100, random_state=42),
    }
    results = {
        "dataset": "synthetic_ci_fixture",
        "split": {"train": len(train), "validation": len(valid), "test": len(test)},
        "models": {},
    }
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(xtr, ytr)
        train_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        metrics = _metrics(model, xt, yt, (time.perf_counter() - start) * 1000 / max(1, len(xt)))
        metrics["training_ms"] = train_ms
        results["models"][name] = metrics
    iso = IsolationForest(n_estimators=100, contamination="auto", random_state=42)
    iso.fit(xtr)
    anomaly = (iso.predict(xt) == -1).astype(int)
    results["anomaly"] = {
        "isolation_forest_review_rate": float(anomaly.mean()),
        "note": "anomaly is not proof of fraud",
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(results, indent=2))
    return results
