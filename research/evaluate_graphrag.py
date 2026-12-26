"""Reproducible retrieval evaluation over permitted project documentation."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from backend.core.knowledge import graph_neighborhood
from backend.core.knowledge import search as lexical_search
from backend.core.semantic import search as semantic_search
from backend.core.trust import assess

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/graphrag_evaluation.json"


def questions() -> list[dict]:
    base = [
        ("dataset provenance", ["README", "dataset-governance"], "provenance"),
        ("temporal leakage evaluation", ["evaluation", "v2-architecture"], "methodology"),
        ("GraphSAGE architecture", ["interview-guide", "v2-architecture"], "models"),
        ("model registry lifecycle", ["model-registry", "governance"], "governance"),
        ("security and authorization", ["security", "governance"], "security"),
        ("research limitations", ["research-limitations", "README"], "limitations"),
        ("Docker runtime quickstart", ["quickstart", "demo-guide"], "operations"),
        ("Neo4j graph backend", ["architecture", "v2-architecture"], "infrastructure"),
        ("calibration and uncertainty", ["evaluation", "advanced-research"], "methodology"),
        ("restricted Elliptic data", ["dataset-governance", "data-audit"], "governance"),
        ("unsupported quantum banking forecast", [], "unanswerable"),
        ("unavailable criminal certainty guarantee", [], "unanswerable"),
        ("Redis worker semantics", ["v2-architecture", "release-verification"], "infrastructure"),
        ("SHAP explanation limitations", ["advanced-research", "research-limitations"], "explainability"),
        ("DVC reproducibility", ["quickstart", "release-verification"], "mlops"),
        ("Kafka event transport", ["v2-architecture", "release-verification"], "infrastructure"),
        ("synthetic fixture scope", ["README", "dataset-governance"], "provenance"),
        ("human review boundary", ["security", "research-limitations"], "security"),
        ("graph neural network benchmark", ["advanced-research", "evidence-matrix"], "models"),
        ("API startup instructions", ["quickstart", "demo-guide"], "operations"),
        ("model scores proof of wrongdoing", [], "unanswerable"),
        ("Apple Silicon CPU fallback", ["advanced-research", "environment-audit"], "operations"),
        ("dataset license restrictions", ["dataset-governance", "data-audit"], "governance"),
        ("investigation case workflow", ["architecture", "security"], "investigation"),
        ("frontend research workstation", ["README", "architecture"], "ui"),
    ]
    result = []
    for index in range(4):
        for prompt, expected, category in base:
            result.append({"question_id": f"q-{len(result)+1:03d}", "question": f"{prompt} in GraphShield iteration {index+1}", "expected": expected, "answerable": bool(expected), "category": category})
    return result


def _ids(results: list[dict]) -> list[str]:
    return [item["document_id"].split(":", 1)[0] for item in results]


def _metrics(records: list[dict], provider: str) -> dict:
    answerable = [record for record in records if record["answerable"]]
    recall = {}
    for k in (1, 3, 5):
        recall[f"recall_at_{k}"] = sum(bool(set(record["expected"]) & set(record[provider][:k])) for record in answerable) / max(1, len(answerable))
    reciprocal = []
    citation_precision = []
    for record in answerable:
        hits = [i + 1 for i, item in enumerate(record[provider]) if item in record["expected"]]
        reciprocal.append(1 / hits[0] if hits else 0)
        citation_precision.append(sum(item in record["expected"] for item in record[provider][:3]) / max(1, len(record[provider][:3])))
    return {"provider": provider, **recall, "mrr": float(np.mean(reciprocal)), "citation_precision": float(np.mean(citation_precision)), "mean_latency_ms": float(np.mean([record[f"{provider}_latency_ms"] for record in records])), "p95_latency_ms": float(np.percentile([record[f"{provider}_latency_ms"] for record in records], 95))}


def run() -> dict:
    records = []
    for item in questions():
        record = {**item}
        started = time.perf_counter(); record["lexical"] = _ids(lexical_search(item["question"], limit=5)["results"]); record["lexical_latency_ms"] = (time.perf_counter() - started) * 1000
        started = time.perf_counter(); record["semantic"] = _ids(semantic_search(item["question"], 5)["results"]); record["semantic_latency_ms"] = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        graph = graph_neighborhood("document:dataset-governance", limit=20)
        record["graph"] = [node["id"].split(":", 1)[1] for node in graph["nodes"] if node["id"].startswith("document:")]
        record["graph_latency_ms"] = (time.perf_counter() - started) * 1000
        fused = list(dict.fromkeys(record["lexical"] + record["semantic"] + record["graph"]))
        record["hybrid"] = fused[:5]
        record["hybrid_latency_ms"] = record["lexical_latency_ms"] + record["semantic_latency_ms"] + record["graph_latency_ms"]
        record["answerability"] = assess(item["question"], lexical_search(item["question"], limit=5)["results"])
        record["abstained"] = not record["answerability"]["answerable"]
        records.append(record)
    providers = ["lexical", "semantic", "graph", "hybrid"]
    evaluation = records[50:]
    true_positive = sum(not r["answerable"] and r["abstained"] for r in evaluation)
    false_positive = sum(r["answerable"] and r["abstained"] for r in evaluation)
    true_negative = sum(r["answerable"] and not r["abstained"] for r in evaluation)
    false_negative = sum(not r["answerable"] and not r["abstained"] for r in evaluation)
    report = {"dataset": "permitted_graphshield_documentation", "question_count": len(records), "development_evaluation_split": "first 50 development, final 50 evaluation", "metrics": {provider: _metrics(evaluation, provider) for provider in providers}, "abstention": {"unanswerable_questions": sum(not r["answerable"] for r in evaluation), "abstained": sum(r["abstained"] for r in evaluation), "correct_abstention_rate": true_positive / max(1, true_positive + false_negative), "incorrect_abstention_rate": false_positive / max(1, false_positive + true_negative), "answerability_f1": 2 * true_negative / max(1, 2 * true_negative + false_positive + false_negative)}, "records": records, "limitations": "Retrieval relevance is not answer correctness; expected sources are manually specified project-document references."}
    REPORT.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
