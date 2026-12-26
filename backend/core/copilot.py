"""Deterministic, evidence-grounded local investigation assistant."""

from __future__ import annotations

from backend.core.serving import gnn_artifact_health

ALLOWED_TOPICS = {"dataset", "models", "evidence", "limitations", "graphsage", "pna"}


def answer(question: str, *, evidence: dict | None = None) -> dict:
    normalized = question.lower().strip()
    if not normalized or len(normalized) > 500:
        raise ValueError("question must contain 1-500 characters")
    if "dataset" in normalized or "provenance" in normalized:
        topic = "dataset"
        response = "The public demonstration uses synthetic_ci_fixture, a deterministic research fixture. AMLSim and Elliptic are separately governed research datasets; Elliptic artifacts remain local-only."
        refs = ["/v1/datasets", "docs/dataset-governance.md"]
    elif "graphsage" in normalized:
        topic = "graphsage"
        response = "GraphSAGE aggregates learned neighbor representations. GraphShield's synthetic serving artifact uses a two-layer GraphSAGE model and reports whether inference used the full snapshot or an explicitly bounded approximation."
        refs = ["/v1/models/synthetic-graphsage-v1", "models/synthetic_graphsage_v1.json"]
    elif "pna" in normalized or "model" in normalized or "evaluated" in normalized:
        topic = "models"
        response = "Measured research models include classical baselines, GNN families, temporal GraphSAGE plus GRU, embeddings, and PNA. Research leaderboard entries are not automatically serving-capable."
        refs = ["/v1/models", "/v1/experiments/gnn"]
    elif "evidence" in normalized or "risk" in normalized or "score" in normalized:
        topic = "evidence"
        response = "A risk score is a research indicator. Evidence consists of the model contract, feature schema, graph context metadata, calibration status, and bounded neighborhood references; it is not proof of wrongdoing."
        refs = ["/v1/inference", "/v1/graph/{node_id}"]
    else:
        topic = "limitations"
        response = "The platform is local-first and research-only. It does not connect to bank accounts, execute transactions, or establish criminal conduct. Outcome-label timing and dataset restrictions limit operational claims."
        refs = ["docs/research-limitations.md", "README.md"]
    return {
        "assistant": "local_evidence_grounded",
        "topic": topic,
        "answer": response,
        "evidence_references": refs,
        "tool_trace": [{"tool": "static_research_registry", "status": "executed", "bounded": True}],
        "model_context": gnn_artifact_health(),
        "provided_evidence": evidence or {},
        "limitations": "Deterministic local assistant; no external provider, shell, SQL, Cypher, network, or transaction execution.",
    }
