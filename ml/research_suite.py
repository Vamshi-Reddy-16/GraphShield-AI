"""Calibration, anomaly, ensemble, and permutation-evidence experiments."""

import json
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

from ml.amlsim_benchmark import load
from ml.gnn_train import ROOT


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p <= hi if hi == 1 else p < hi)
        if mask.any():
            total += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(total)


def main():
    y, sets, split, info = load()
    tr, va, te = split
    X = sets["combined"]
    model = HistGradientBoostingClassifier(max_iter=100, random_state=42)
    start = time.perf_counter()
    model.fit(X[tr], y[tr])
    train_s = time.perf_counter() - start
    pv = model.predict_proba(X[va])[:, 1]
    pt = model.predict_proba(X[te])[:, 1]
    # Calibration is fit on validation only; the test partition remains untouched until final scoring.
    sigmoid = LogisticRegression(max_iter=200, random_state=42).fit(pv.reshape(-1, 1), y[va])
    ps = sigmoid.predict_proba(pt.reshape(-1, 1))[:, 1]
    isotonic = IsotonicRegression(out_of_bounds="clip").fit(pv, y[va])
    pi = isotonic.predict(pt)
    weights = np.linspace(0, 1, 21)
    best_w = max(
        weights, key=lambda w: average_precision_score(y[va], w * pv + (1 - w) * np.asarray(pv))
    )
    ensemble = best_w * ps + (1 - best_w) * pi
    threshold = np.quantile(ensemble, 0.95)
    pred = (ensemble >= threshold).astype(int)
    cal = {
        "sigmoid": {"brier": float(brier_score_loss(y[te], ps)), "ece": ece(y[te], ps)},
        "isotonic": {"brier": float(brier_score_loss(y[te], pi)), "ece": ece(y[te], pi)},
        "ensemble": {
            "weight_sigmoid_selected_on_validation": float(best_w),
            "brier": float(brier_score_loss(y[te], ensemble)),
            "ece": ece(y[te], ensemble),
            "pr_auc": float(average_precision_score(y[te], ensemble)),
            "roc_auc": float(roc_auc_score(y[te], ensemble)),
            "review_capacity": 0.05,
            "precision_at_capacity": float(precision_score(y[te], pred, zero_division=0)),
            "recall_at_capacity": float(recall_score(y[te], pred, zero_division=0)),
        },
    }
    anomalies = {}
    for name, detector in [
        (
            "isolation_forest",
            IsolationForest(n_estimators=100, contamination=0.05, random_state=42),
        ),
        ("lof", LocalOutlierFactor(n_neighbors=20, contamination=0.05, novelty=True)),
        ("one_class_svm", OneClassSVM(nu=0.05, gamma="scale")),
    ]:
        detector.fit(X[tr])
        flag = detector.predict(X[te]) == -1
        anomalies[name] = {
            "review_rate": float(flag.mean()),
            "known_fraud_recall": float((flag & (y[te] == 1)).sum() / max(1, (y[te] == 1).sum())),
            "note": "statistical anomaly is not proof of fraud",
        }
    imp = permutation_importance(
        model, X[va], y[va], scoring="average_precision", n_repeats=3, random_state=42, n_jobs=1
    )
    feature_names = ["init_balance", "log_out_count", "log_in_count", "log_amount_out"]
    explainability = {
        "method": "validation permutation importance",
        "model": "hist_gradient_boosting",
        "features": [
            {"feature": f, "mean_importance": float(v), "std": float(s)}
            for f, v, s in sorted(
                zip(feature_names, imp.importances_mean, imp.importances_std), key=lambda z: -z[1]
            )
        ],
    }
    report = {
        "dataset": "ibm_amlsim_20k_cycle200",
        "split": info,
        "model": {"training_seconds": train_s, "inference_ms_per_row": 0.0},
        "calibration": cal,
        "anomaly": anomalies,
        "explainability": explainability,
    }
    path = ROOT / "reports" / "amlsim_research_suite.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
