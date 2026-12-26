import os

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.skipif(not os.getenv("DATABASE_URL", "").startswith("postgres"), reason="PostgreSQL service not configured")


def test_postgres_auth_cases_reviews_and_model_records():
    from backend.app import app
    from backend.core import postgres_store
    from backend.core.config import DATA_DIR
    from backend.core.serving import artifact_health
    from ml.fixture import write_fixture
    from scripts.build_serving_artifacts import build_artifact

    write_fixture(DATA_DIR / "synthetic_ci_fixture.csv")
    build_artifact()
    os.environ["GRAPHSHIELD_ALLOW_REGISTRATION"] = "1"
    os.environ["GRAPHSHIELD_AUTH_REQUIRED"] = "1"
    client = TestClient(app)
    email = "postgres-application@example.test"
    client.post("/v1/auth/register", json={"email": email, "password": "postgres-secure-password-123", "role": "administrator"})
    login = client.post("/v1/auth/login", json={"email": email, "password": "postgres-secure-password-123"})
    assert login.status_code == 200
    csrf = login.json()["csrf_token"]
    headers = {"x-csrf-token": csrf}
    created = client.post("/v1/cases", headers=headers, json={"project_id": "postgres-project", "title": "Postgres case", "node_id": "acct-001", "dataset_id": "synthetic_ci_fixture"})
    assert created.status_code == 201
    case_id = created.json()["case_id"]
    assert client.get(f"/v1/cases/{case_id}?project_id=postgres-project").json()["project_id"] == "postgres-project"
    assert client.patch(f"/v1/cases/{case_id}", headers=headers, json={"project_id": "postgres-project", "status": "UNDER_REVIEW", "note": "verified"}).status_code == 200
    assert len(client.get(f"/v1/cases/{case_id}/events?project_id=postgres-project").json()["items"]) == 2
    review = client.post("/v1/reviews", headers=headers, json={"transaction_id": "tx-pg", "dataset_id": "synthetic_ci_fixture"})
    assert review.status_code == 201
    health = artifact_health()
    registered = client.post("/v1/governance/models", headers=headers, json={"model_id": "synthetic-logistic-v1", "version": "v1", "architecture": "LogisticRegression", "dataset_id": "synthetic_ci_fixture", "artifact_sha256": health["checksum"], "feature_schema": ["amount"], "validation_evidence": {"pr_auc": 0.5}})
    assert registered.status_code == 201
    assert postgres_store.job_get("missing") is None
