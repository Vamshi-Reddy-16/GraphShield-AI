from fastapi.testclient import TestClient

from backend.app import app
from backend.core.config import DATA_DIR
from ml.fixture import write_fixture


def test_health_and_bounded_graph():
    write_fixture(DATA_DIR / "synthetic_ci_fixture.csv")
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    result = client.get("/v1/graph/acct-001?depth=1&limit=10")
    assert result.status_code == 200
    assert len(result.json()["nodes"]) <= 10
