"""Bounded champion/challenger evaluation over deterministic synthetic replay."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, precision_score, recall_score

from backend.core.replay import replay_events
from backend.core.serving import ArtifactError, infer_gnn

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/continuous_evaluation.json"


def run(limit: int = 40) -> dict:
    rows = replay_events(0, limit)
    records = []
    failures = 0
    started = time.perf_counter()
    for row in rows:
        node_id = row["sender"]
        item = {"transaction_id": row["transaction_id"], "node_id": node_id, "label": int(row.get("label", -1))}
        try:
            champion = infer_gnn(node_id, model_id="synthetic-graphsage-v1")
            challenger = infer_gnn(node_id, model_id="synthetic-pna-v1")
            item.update({"champion_score": champion["risk_score"], "challenger_score": challenger["risk_score"], "champion_ms": champion["inference_ms"], "challenger_ms": challenger["inference_ms"], "disagreement": abs(champion["risk_score"] - challenger["risk_score"])})
        except (ArtifactError, ValueError):
            failures += 1
            item["status"] = "inference_unavailable"
        records.append(item)
    labeled = [record for record in records if record.get("label") in (0, 1) and "champion_score" in record]
    metrics = {"labeled_count": len(labeled)}
    if labeled and len({record["label"] for record in labeled}) == 2:
        labels = np.asarray([record["label"] for record in labeled])
        scores = np.asarray([record["champion_score"] for record in labeled])
        predictions = (scores >= 0.5).astype(int)
        metrics.update({"average_precision": float(average_precision_score(labels, scores)), "precision": float(precision_score(labels, predictions, zero_division=0)), "recall": float(recall_score(labels, predictions, zero_division=0)), "brier_score": float(brier_score_loss(labels, scores))})
    result = {"dataset": "synthetic_ci_fixture", "champion": "synthetic-graphsage-v1", "challenger": "synthetic-pna-v1", "events": len(records), "failed_events": failures, "processing_seconds": time.perf_counter() - started, "metrics": metrics, "mean_disagreement": float(np.mean([record.get("disagreement", 0) for record in records])), "records": records, "promotion": "challenger does not replace champion automatically; explicit governance transition required", "limitations": "Synthetic replay only; no operational outcome timing claim."}
    REPORT.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
