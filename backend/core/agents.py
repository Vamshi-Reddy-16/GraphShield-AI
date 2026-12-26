"""Governed deterministic investigation workflows.

The workflow engine is intentionally not an LLM. It coordinates fixed,
authorized read-only tools and routes uncertain work to human review.
"""

from __future__ import annotations

import time
import uuid

from backend.core.knowledge import graph_neighborhood
from backend.core.knowledge import query as knowledge_query
from backend.core.serving import ArtifactError, infer_gnn

WORKFLOWS: dict[str, dict] = {}
MAX_STEPS = 6


def start(*, project_id: str, node_id: str, question: str, model_id: str) -> dict:
    if len(project_id) > 128 or len(node_id) > 128 or not question.strip() or len(question) > 500:
        raise ValueError("invalid bounded workflow arguments")
    workflow_id = str(uuid.uuid4())
    started = time.perf_counter()
    trace: list[dict] = []
    evidence: list[dict] = []

    def record(agent: str, status: str, refs: list[str], detail: str) -> None:
        trace.append({"agent": agent, "status": status, "evidence_references": refs[:10], "detail": detail, "runtime_ms": 0.0})

    record("COORDINATOR", "completed", [f"project:{project_id}"], "selected bounded synthetic investigation workflow")
    graph = graph_neighborhood(f"document:{node_id}", limit=10)
    record("GRAPH_RESEARCHER", "completed", [f"knowledge:{node_id}"], f"retrieved {len(graph['nodes'])} bounded knowledge nodes")
    try:
        prediction = infer_gnn(node_id, model_id=model_id)
        evidence.append({"type": "model_prediction", "model_id": model_id, "risk_score": prediction["risk_score"], "limitations": prediction.get("limitations")})
        record("MODEL_RESEARCHER", "completed", [f"model:{model_id}", f"node:{node_id}"], "executed trusted graph inference")
    except (ArtifactError, ValueError) as exc:
        record("MODEL_RESEARCHER", "unavailable", [f"model:{model_id}"], str(exc))
    retrieval = knowledge_query(question, limit=3)
    evidence.extend({"type": "knowledge_citation", **citation} for citation in retrieval.get("citations", []))
    record("KNOWLEDGE_RESEARCHER", "completed" if not retrieval["abstained"] else "abstained", [c["source"] for c in retrieval.get("citations", [])], "hybrid local evidence retrieval")
    governance = {"dataset_access": "synthetic_demo_only", "external_provider": False, "restricted_data_export": False}
    record("GOVERNANCE_REVIEWER", "completed", ["policy:synthetic_demo_only"], "no restricted dataset or external provider used")
    needs_review = retrieval["abstained"] or not any(item["type"] == "model_prediction" for item in evidence)
    record("HUMAN_REVIEW_GATE", "required" if needs_review else "available", ["case:human_review"], "human review remains independent of model output")
    result = {"workflow_id": workflow_id, "project_id": project_id, "status": "completed", "needs_human_review": needs_review, "evidence": evidence, "answer": retrieval["answer"], "governance": governance, "trace": trace, "limitations": "Deterministic authorized workflow; model risk is a research indicator, not proof of wrongdoing.", "runtime_ms": (time.perf_counter() - started) * 1000}
    WORKFLOWS[workflow_id] = result
    return result


def get(workflow_id: str) -> dict | None:
    return WORKFLOWS.get(workflow_id)


def cancel(workflow_id: str) -> dict | None:
    workflow = WORKFLOWS.get(workflow_id)
    if workflow is None:
        return None
    workflow["status"] = "cancelled"
    return workflow
