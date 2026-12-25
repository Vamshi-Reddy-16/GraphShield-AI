"""Bounded validation-only Optuna study for the AMLSim LightGBM baseline."""

import json
import time

import optuna
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score

from ml.amlsim_benchmark import load
from ml.gnn_train import ROOT


def main():
    y, sets, split, info = load()
    tr, va, _ = split
    X = sets["combined"]

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 60, 180),
            "num_leaves": trial.suggest_int("num_leaves", 7, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "class_weight": "balanced",
            "verbosity": -1,
            "n_jobs": 1,
            "random_state": 42,
        }
        model = LGBMClassifier(**params)
        start = time.perf_counter()
        model.fit(X[tr], y[tr])
        probability = model.predict_proba(X[va])[:, 1]
        trial.set_user_attr("training_seconds", time.perf_counter() - start)
        return float(average_precision_score(y[va], probability))

    storage = f"sqlite:///{ROOT / 'data/optuna_amlsim.db'}"
    study = optuna.create_study(
        study_name="amlsim-lightgbm-validation-pr-auc",
        storage=storage,
        load_if_exists=True,
        direction="maximize",
    )
    remaining = max(0, 10 - len(study.trials))
    if remaining:
        study.optimize(objective, n_trials=remaining, gc_after_trial=True)
    report = {
        "study": study.study_name,
        "dataset": "ibm_amlsim_20k_cycle200",
        "objective": "validation average_precision_score; final test labels were not used",
        "split": info,
        "trial_count": len(study.trials),
        "best_validation_pr_auc": study.best_value,
        "best_params": study.best_params,
        "trials": [
            {
                "number": trial.number,
                "state": trial.state.name,
                "value": trial.value,
                "params": trial.params,
                "training_seconds": trial.user_attrs.get("training_seconds"),
            }
            for trial in study.trials
        ],
    }
    path = ROOT / "reports/optuna_amlsim.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
