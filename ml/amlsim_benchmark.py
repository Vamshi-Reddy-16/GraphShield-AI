"""Classical benchmark on the acquired AMLSim sample using the same split."""

import json
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from ml.gnn_train import ROOT


def load():
    base = ROOT / "data/raw/amlsim/20K_cycle200"
    nodes = pd.read_csv(base / "nodes.csv")
    edges = pd.read_csv(base / "transactions.csv")
    n = len(nodes)
    cutoff = float(np.quantile(edges.time, 0.6))
    e = edges[edges.time <= cutoff]
    out = np.bincount(e.sourceNodeId, minlength=n)
    inc = np.bincount(e.targetNodeId, minlength=n)
    amount = np.zeros(n)
    np.add.at(amount, e.sourceNodeId, e.value.to_numpy())
    base_x = nodes[["init_balance"]].to_numpy()
    graph_x = np.column_stack([np.log1p(out), np.log1p(inc), np.log1p(amount)])
    idx = np.arange(n)
    tr, ho = train_test_split(idx, test_size=0.4, stratify=nodes.isFraud, random_state=42)
    va, te = train_test_split(ho, test_size=0.5, stratify=nodes.isFraud.iloc[ho], random_state=42)
    return (
        nodes.isFraud.to_numpy(),
        {"transaction": base_x, "graph": graph_x, "combined": np.column_stack([base_x, graph_x])},
        (tr, va, te),
        {
            "cutoff_train": cutoff,
            "train": len(tr),
            "validation": len(va),
            "test": len(te),
            "prevalence": float(nodes.isFraud.mean()),
        },
    )


def score(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = __import__("sklearn").metrics.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "fraud_f1": float(f1_score(y, pred, zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "specificity": float(tn / max(1, tn + fp)),
        "false_positive_rate": float(fp / max(1, fp + tn)),
        "false_negative_rate": float(fn / max(1, fn + tp)),
    }


def predict_scores(model, values):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(values)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(values)
    return model.predict(values)


def main():
    y, sets, split, info = load()
    tr, va, te = split
    results = {"dataset": "ibm_amlsim_20k_cycle200", "split": info, "models": {}}
    pos = max(1, int(y[tr].sum()))
    neg = max(1, int(len(tr) - y[tr].sum()))
    weight = neg / pos
    models = {
        "logistic_regression": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=300, random_state=42),
        ),
        "decision_tree": lambda: HistGradientBoostingClassifier(max_iter=80, random_state=42),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=120, class_weight="balanced", random_state=42, n_jobs=1
        ),
        "extra_trees": lambda: ExtraTreesClassifier(
            n_estimators=120, class_weight="balanced", random_state=42, n_jobs=1
        ),
        "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(
            max_iter=100, random_state=42
        ),
        "xgboost": lambda: XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
        ),
        "lightgbm": lambda: LGBMClassifier(
            n_estimators=100,
            num_leaves=31,
            learning_rate=0.05,
            class_weight="balanced",
            verbosity=-1,
            random_state=42,
            n_jobs=1,
        ),
        "catboost": lambda: CatBoostClassifier(
            iterations=100,
            depth=5,
            learning_rate=0.08,
            verbose=False,
            auto_class_weights="Balanced",
            random_seed=42,
        ),
        "linear_svm": lambda: make_pipeline(
            StandardScaler(), LinearSVC(class_weight="balanced", random_state=42)
        ),
        "mlp": lambda: make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(32,), max_iter=150, early_stopping=True, random_state=42
            ),
        ),
    }
    for representation, X in sets.items():
        results["models"][representation] = {}
        for name, factory in models.items():
            model = factory()
            start = time.perf_counter()
            model.fit(X[tr], y[tr])
            train_s = time.perf_counter() - start
            pv = predict_scores(model, X[va])
            pt = predict_scores(model, X[te])
            thresholds = np.linspace(float(np.min(pv)), float(np.max(pv)), 101)
            threshold = max(
                thresholds, key=lambda z: f1_score(y[va], (pv >= z).astype(int), zero_division=0)
            )
            start = time.perf_counter()
            _ = predict_scores(model, X[te])
            latency = (time.perf_counter() - start) / len(te) * 1000
            results["models"][representation][name] = {
                "validation_threshold": float(threshold),
                "training_seconds": train_s,
                "inference_ms_per_row": latency,
                "test": score(y[te], pt, threshold),
            }
    path = ROOT / "reports" / "amlsim_classical_benchmark.json"
    path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
