"""Large-scale Elliptic known-label classification with chronological partitions."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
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
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/elliptic_classical_benchmark.json'


def load():
    base = ROOT / "data/raw/elliptic"
    f = pd.read_csv(base / "elliptic_txs_features.csv", header=None).rename(columns={0: "txId", 1: "time"})
    f["row_id"] = np.arange(len(f))
    c = pd.read_csv(base / "elliptic_txs_classes.csv")
    e = pd.read_csv(base / "elliptic_txs_edgelist.csv")
    d = f.merge(c, on="txId", how="left")
    known = d[d["class"].isin(["1", "2"])].copy()
    known["label"] = (known["class"] == "1").astype(int)
    n = len(f)
    ids = {value: i for i, value in enumerate(f.txId)}
    e = e[e.txId1.isin(ids) & e.txId2.isin(ids)].copy()
    e["u"] = e.txId1.map(ids)
    e["v"] = e.txId2.map(ids)
    train_nodes = set(f.loc[f.time <= 25, "txId"])
    e_train = e[e.u.isin([ids[x] for x in train_nodes]) & e.v.isin([ids[x] for x in train_nodes])]
    indeg = np.bincount(e_train.v, minlength=n)
    outdeg = np.bincount(e_train.u, minlength=n)
    graph = np.column_stack([np.log1p(indeg), np.log1p(outdeg)]).astype("float32")
    orig = f.iloc[:, 2:-1].to_numpy(dtype="float32")
    known_pos = known.reset_index(drop=True)
    train = np.flatnonzero(known_pos.time.to_numpy() <= 25)
    valid = np.flatnonzero((known_pos.time.to_numpy() >= 26) & (known_pos.time.to_numpy() <= 34))
    test = np.flatnonzero(known_pos.time.to_numpy() >= 35)
    rows = known_pos.row_id.to_numpy()
    info = {
        "nodes": len(f),
        "edges": len(e),
        "known_rows": len(known_pos),
        "unknown_rows": int((d["class"] == "unknown").sum()),
        "train_time_steps": "1-25",
        "validation_time_steps": "26-34",
        "test_time_steps": "35-49",
        "train_known": len(train),
        "validation_known": len(valid),
        "test_known": len(test),
        "train_illicit": int(known_pos.loc[train, "label"].sum()),
        "validation_illicit": int(known_pos.loc[valid, "label"].sum()),
        "test_illicit": int(known_pos.loc[test, "label"].sum()),
        "feature_note": "original feature semantics and aggregated-neighbor timing are not proven operational; reported as retrospective benchmark",
    }
    return known_pos, orig[rows], graph[rows], (train, valid, test), info


def metric(y, p, t):
    z = (p >= t).astype(int)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "precision": float(precision_score(y, z, zero_division=0)),
        "recall": float(recall_score(y, z, zero_division=0)),
        "fraud_f1": float(f1_score(y, z, zero_division=0)),
        "macro_f1": float(f1_score(y, z, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, z)),
        "balanced_accuracy": float(balanced_accuracy_score(y, z)),
    }


def main():
    known, orig, graph, split, info = load()
    tr, va, te = split
    y = known.label.to_numpy()
    results = {"dataset": "elliptic_bitcoin_pyG_mirror", "protocol": info, "representations": {}}
    representations = [
        ("original", orig),
        ("graph", graph),
        ("combined", np.column_stack([orig, graph])),
    ]
    for name, X in representations:
        scaler = StandardScaler().fit(X[tr])
        Xs = scaler.transform(X)
        results["representations"][name] = {}
        models = {
            "logistic": LogisticRegression(class_weight="balanced", max_iter=300, n_jobs=1, random_state=42),
            "extra_trees": ExtraTreesClassifier(n_estimators=80, class_weight="balanced", n_jobs=1, random_state=42),
            "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=100, random_state=42),
            "lightgbm": LGBMClassifier(n_estimators=120, learning_rate=0.05, num_leaves=31, class_weight="balanced", verbosity=-1, n_jobs=1, random_state=42),
        }
        for model_name, model in models.items():
            start = time.perf_counter()
            model.fit(Xs[tr], y[tr])
            train_s = time.perf_counter() - start
            pv = model.predict_proba(Xs[va])[:, 1]
            pt = model.predict_proba(Xs[te])[:, 1]
            thresholds = np.linspace(np.quantile(pv, 0.01), np.quantile(pv, 0.99), 101)
            threshold = max(thresholds, key=lambda q: f1_score(y[va], (pv >= q).astype(int), zero_division=0))
            t0 = time.perf_counter()
            model.predict_proba(Xs[te])
            latency = (time.perf_counter() - t0) / len(te) * 1000
            results["representations"][name][model_name] = {
                "training_seconds": train_s,
                "inference_ms_per_row": latency,
                "validation_threshold": float(threshold),
                "test": metric(y[te], pt, threshold),
                "class_prevalence": float(y[te].mean()),
            }
    REPORT.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
