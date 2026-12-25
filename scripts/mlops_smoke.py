"""Log measured local artifacts to MLflow and retrieve the run by ID."""

import hashlib
import json
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parents[1]


def main():
    mlflow.set_tracking_uri(f"file://{ROOT / 'mlruns'}")
    mlflow.set_experiment("graphshield-local")
    report_path = ROOT / "reports" / "classical_benchmark.json"
    gnn_path = ROOT / "reports" / "gnn_amlsim_suite.json"
    with mlflow.start_run(run_name="verified-local-benchmarks") as run:
        report = json.loads(report_path.read_text())
        mlflow.log_param("dataset", report["dataset"])
        mlflow.log_param("split", json.dumps(report["split"], sort_keys=True))
        mlflow.log_param(
            "dataset_sha256",
            hashlib.sha256((ROOT / "data/synthetic_ci_fixture.csv").read_bytes()).hexdigest(),
        )
        for name, metrics in report["models"].items():
            mlflow.log_metric(f"{name}_pr_auc", metrics["pr_auc"])
            mlflow.log_metric(f"{name}_recall", metrics["recall"])
        mlflow.log_artifact(str(report_path), artifact_path="reports")
        if gnn_path.exists():
            mlflow.log_artifact(str(gnn_path), artifact_path="reports")
        run_id = run.info.run_id
    client = mlflow.MlflowClient(tracking_uri=f"file://{ROOT / 'mlruns'}")
    fetched = client.get_run(run_id)
    result = {
        "run_id": run_id,
        "status": fetched.info.status,
        "artifact_uri": fetched.info.artifact_uri,
        "metric_count": len(fetched.data.metrics),
        "retrieved": True,
    }
    (ROOT / "reports" / "mlflow_smoke.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
