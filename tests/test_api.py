from fastapi.testclient import TestClient

from backend.app import app
from backend.core.config import DATA_DIR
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
