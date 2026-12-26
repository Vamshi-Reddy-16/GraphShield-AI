import pytest
from fastapi.testclient import TestClient

from backend.app import app
from backend.core.config import DATA_DIR
from backend.core.serving import artifact_health
from ml.fixture import write_fixture
from scripts.build_serving_artifacts import build_artifact


def test_health_and_bounded_graph():
    write_fixture(DATA_DIR / "synthetic_ci_fixture.csv")
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    result = client.get("/v1/graph/acct-001?depth=1&limit=10")
    assert result.status_code == 200
    assert len(result.json()["nodes"]) <= 10


def test_review_lifecycle_and_experiment_routes():
    write_fixture(DATA_DIR / "synthetic_ci_fixture.csv")
    client = TestClient(app)
    created = client.post("/v1/reviews", json={"transaction_id": "tx-0001", "dataset_id": "synthetic_ci_fixture", "note": "needs context"})
    assert created.status_code == 201
    review_id = created.json()["review_id"]
    assert client.patch(f"/v1/reviews/{review_id}", json={"state": "reviewed", "note": "review complete"}).status_code == 200
    assert client.get("/v1/reviews").json()["items"][0]["state"] == "reviewed"
    assert client.get("/v1/experiments/gnn").status_code == 200
    assert client.get("/v1/experiments/gnn-advanced").status_code == 200
    assert client.get("/v1/experiments/embeddings").status_code == 200
    assert client.get("/v1/experiments/protocol-audit").status_code == 200
    assert client.get("/v1/experiments/temporal-gnn").status_code in (200, 404)
    assert client.get("/v1/experiments/scalability").status_code in (200, 404)
    replay = client.get("/v1/replay?start=0&limit=3")
    assert replay.status_code == 200 and len(replay.json()["events"]) == 3


def test_configured_review_authentication(monkeypatch):
    monkeypatch.setenv("GRAPHSHIELD_API_TOKEN", "test-token")
    client = TestClient(app)
    payload = {"transaction_id": "tx-0003", "dataset_id": "synthetic_ci_fixture"}
    assert client.post("/v1/reviews", json=payload).status_code == 401
    assert client.post("/v1/reviews", json=payload, headers={"x-api-key": "test-token"}).status_code == 201
    assert client.get("/v1/experiments/amlsim-classical").status_code == 200
    assert client.get("/v1/models").json()["items"][-1]["state"] == "unavailable"


def test_model_contract_and_local_job_lifecycle(monkeypatch):
    write_fixture(DATA_DIR / "synthetic_ci_fixture.csv")
    build_artifact()
    monkeypatch.setenv("GRAPHSHIELD_API_TOKEN", "job-token")
    client = TestClient(app)
    assert client.get("/v1/models/not-configured").status_code == 404
    assert client.get("/v1/model-registry").status_code == 200
    health = client.get("/v1/models/synthetic-logistic-v1/health")
    assert health.status_code == 200 and health.json()["available"] is True
    inference = client.post("/v1/inference", json={"transaction_id": "tx-0001"})
    assert inference.status_code == 200
    assert 0 <= inference.json()["risk_score"] <= 1
    assert client.post("/v1/inference", json={"model_id": "missing", "transaction_id": "tx-0001"}).status_code == 404
    gnn_health = client.get("/v1/models/synthetic-graphsage-v1/health")
    if gnn_health.json().get("available"):
        gnn = client.post("/v1/inference", json={"model_id": "synthetic-graphsage-v1", "node_id": "acct-001"})
        assert gnn.status_code == 200
        assert gnn.json()["graph_context"]["mode"] == "full_snapshot"
        batch = client.post(
            "/v1/inference/batch",
            json={"requests": [{"model_id": "synthetic-logistic-v1", "transaction_id": "tx-0001"}, {"model_id": "synthetic-graphsage-v1", "node_id": "acct-001"}]},
        )
        assert batch.status_code == 200 and batch.json()["count"] == 2
    else:
        assert gnn_health.json()["available"] is False
    response = client.post(
        "/v1/jobs",
        headers={"x-api-key": "job-token", "idempotency-key": "replay-1"},
        json={"task": "historical_replay", "start": 0, "limit": 2},
    )
    assert response.status_code == 202
    job = response.json()
    duplicate = client.post(
        "/v1/jobs",
        headers={"x-api-key": "job-token", "idempotency-key": "replay-1"},
        json={"task": "historical_replay", "start": 0, "limit": 2},
    )
    assert duplicate.json()["job_id"] == job["job_id"]
    import time

    for _ in range(20):
        status = client.get(f"/v1/jobs/{job['job_id']}").json()
        if status["status"] == "completed":
            assert len(status["result"]["events"]) == 2
            break
        time.sleep(0.01)
    else:
        raise AssertionError("local job did not complete")


def test_case_copilot_and_monitoring_contracts():
    client = TestClient(app)
    created = client.post(
        "/v1/cases",
        json={"title": "Synthetic case", "node_id": "acct-001", "dataset_id": "synthetic_ci_fixture", "evidence": {"source": "test"}},
    )
    assert created.status_code == 201
    case_id = created.json()["case_id"]
    updated = client.patch(f"/v1/cases/{case_id}", json={"status": "UNDER_REVIEW", "note": "bounded evidence"})
    assert updated.status_code == 200
    detail = client.get(f"/v1/cases/{case_id}").json()
    assert detail["status"] == "UNDER_REVIEW"
    assert len(detail["events"]) >= 2
    copilot = client.post("/v1/copilot/query", json={"question": "What evidence contributed to this score?"})
    assert copilot.status_code == 200
    assert copilot.json()["assistant"] == "local_evidence_grounded"
    assert client.get("/v1/graph-backend").json()["available"] is True
    assert "privacy" in client.get("/v1/monitoring").json()


def test_gnn_explanation_contract():
    client = TestClient(app)
    response = client.post("/v1/explanations/gnn", json={"node_id": "acct-001", "epochs": 2})
    assert response.status_code in (200, 503)
    if response.status_code == 200:
        payload = response.json()
        assert payload["method"] == "GNNExplainer"
        assert payload["feature_contributions"]
        assert payload["relevant_edges"]


def test_argon2_session_and_csrf_roles(monkeypatch):
    monkeypatch.setenv("GRAPHSHIELD_ALLOW_REGISTRATION", "1")
    monkeypatch.setenv("GRAPHSHIELD_AUTH_REQUIRED", "1")
    client = TestClient(app)
    registered = client.post(
        "/v1/auth/register",
        json={"email": "analyst@example.test", "password": "a-secure-password-123", "role": "analyst"},
    )
    assert registered.status_code in (201, 400)
    login_response = client.post(
        "/v1/auth/login",
        json={"email": "analyst@example.test", "password": "a-secure-password-123"},
    )
    assert login_response.status_code == 200
    csrf = login_response.json()["csrf_token"]
    assert client.get("/v1/auth/me").status_code == 200
    payload = {"transaction_id": "tx-auth", "dataset_id": "synthetic_ci_fixture"}
    assert client.post("/v1/reviews", json=payload).status_code == 403
    assert client.post("/v1/reviews", json=payload, headers={"x-csrf-token": csrf}).status_code == 201
    assert client.post("/v1/auth/logout").status_code == 200
    assert client.get("/v1/auth/me").status_code == 401


def test_governance_register_promote_and_audit(monkeypatch):
    build_artifact()
    model_id = "synthetic-logistic-v1"
    health = artifact_health()
    assert health["available"] is True
    client = TestClient(app)
    payload = {
        "model_id": model_id,
        "version": "v1",
        "architecture": "LogisticRegression",
        "dataset_id": "synthetic_ci_fixture",
        "artifact_sha256": health["checksum"],
        "feature_schema": ["amount", "hour", "sender_degree", "receiver_degree"],
        "validation_evidence": {"pr_auc": 0.5},
    }
    registered = client.post("/v1/governance/models", json=payload)
    assert registered.status_code == 201
    assert client.post(f"/v1/governance/models/{model_id}/transition", json={"state": "VALIDATED"}).status_code == 200
    assert client.post(f"/v1/governance/models/{model_id}/transition", json={"state": "CHAMPION"}).status_code == 200
    models = client.get("/v1/governance/models").json()["items"]
    record = next(item for item in models if item["model_id"] == model_id)
    assert record["state"] == "CHAMPION"
    assert client.get(f"/v1/governance/models/{model_id}/events").json()["items"]
    payload["artifact_sha256"] = "0" * 64
    assert client.post("/v1/governance/models", json=payload).status_code == 400


def test_drift_endpoint_distinguishes_insufficient_and_shifted_data():
    client = TestClient(app)
    assert client.post("/v1/monitoring/drift", json={"reference": [1, 2], "current": [1, 2]}).json()["status"] == "insufficient_data"
    stable = client.post("/v1/monitoring/drift", json={"reference": list(range(20)), "current": list(range(20))}).json()
    shifted = client.post("/v1/monitoring/drift", json={"reference": list(range(20)), "current": [100 + item for item in range(20)]}).json()
    assert stable["status"] == "stable_reference"
    assert shifted["status"] == "shift_detected"


def test_v3_knowledge_graph_and_rag_contracts():
    client = TestClient(app)
    health = client.get("/v1/knowledge/health")
    assert health.status_code == 200
    assert health.json()["knowledge_nodes"] >= 3
    search = client.get("/v1/knowledge/search", params={"q": "dataset governance"})
    assert search.status_code == 200
    assert search.json()["results"]
    rag = client.post("/v1/graphrag/query", json={"question": "What are the dataset limitations?"})
    assert rag.status_code == 200
    assert rag.json()["assistant"] == "local_graph_rag"
    assert rag.json()["citations"]
    neighborhood = client.get("/v1/knowledge/neighborhood/document:dataset-governance")
    assert neighborhood.status_code == 200


def test_v3_semantic_retrieval_and_governed_agent_workflow():
    client = TestClient(app)
    semantic = client.get("/v1/retrieval/semantic", params={"q": "temporal graph leakage"})
    assert semantic.status_code == 200
    assert semantic.json()["embedding_model"] == "sklearn_tfidf_truncated_svd"
    workflow = client.post("/v1/agents/investigations", json={"node_id": "acct-001", "question": "What evidence supports this investigation?"})
    assert workflow.status_code == 202
    body = workflow.json()
    assert body["status"] == "completed"
    assert body["trace"]
    trace = client.get(f"/v1/agents/investigations/{body['workflow_id']}/trace")
    assert trace.status_code == 200
    assert any(item["agent"] == "GOVERNANCE_REVIEWER" for item in trace.json()["trace"])
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "graphshield_http_requests_total" in metrics.text


def test_v3_agent_requires_auth_when_application_auth_is_enabled(monkeypatch):
    monkeypatch.setenv("GRAPHSHIELD_AUTH_REQUIRED", "1")
    client = TestClient(app)
    response = client.post("/v1/agents/investigations", json={"node_id": "acct-001", "question": "restricted"})
    assert response.status_code == 401


def test_v3_research_pdf_export_contract():
    client = TestClient(app)
    response = client.get("/v1/reports/research.pdf")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF-")


def test_v4_graph_rag_abstains_on_unsupported_query():
    client = TestClient(app)
    response = client.post("/v1/graphrag/query", json={"question": "quantum banking forecast guarantee"})
    assert response.status_code == 200
    body = response.json()
    assert body["abstained"] is True
    assert body["answerability"]["reason"] == "insufficient_corpus_support"


def test_v41_telemetry_status_is_explicit_and_safe():
    response = TestClient(app).get("/v1/system/telemetry")
    assert response.status_code == 200
    body = response.json()
    assert body["telemetry"]["available"] is False
    assert "identifiers" in body["privacy"]


def test_local_event_transport_is_idempotent_and_scores_synthetic_node():
    client = TestClient(app)
    event = {"event_id": "evt-test-1", "transaction_id": "tx-0001", "node_id": "acct-001"}
    first = client.post("/v1/events/transaction", json=event)
    second = client.post("/v1/events/transaction", json=event)
    assert first.status_code == 202 and first.json()["status"] in {"completed", "accepted"}
    assert second.json()["status"] == "duplicate"
    assert client.get("/v1/events").json()["counts"]["duplicates"] >= 1


def test_shap_classical_explanation_contract():
    pytest.importorskip("shap")
    write_fixture(DATA_DIR / "synthetic_ci_fixture.csv")
    build_artifact()
    response = TestClient(app).post("/v1/explanations/classical", json={"transaction_id": "tx-0001"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["method"] == "SHAP LinearExplainer"
    assert payload["model_version"] == "1.0.0"
    assert len(payload["feature_contributions"]) == 3
