import json

import pytest

from backend.core.config import DATA_DIR
from backend.core.serving import ArtifactError, infer_gnn, load_artifact
from ml.fixture import write_fixture
from ml.serving_gnn import graph_runtime_available
from scripts.build_gnn_serving_artifacts import build_artifact as build_gnn_artifact
from scripts.build_serving_suite import ARCHITECTURES, build_suite


def test_serving_artifact_rejects_missing_and_corrupt_files(tmp_path):
    with pytest.raises(ArtifactError, match="unavailable"):
        load_artifact(tmp_path / "missing.json")
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text(json.dumps({"model_id": "synthetic-logistic-v1", "artifact_sha256": "bad"}))
    with pytest.raises(ArtifactError, match="checksum"):
        load_artifact(corrupt)


def test_graphsage_serving_uses_real_graph_context():
    if not graph_runtime_available():
        pytest.skip("optional graph runtime is not installed")
    write_fixture(DATA_DIR / "synthetic_ci_fixture.csv")
    build_gnn_artifact()
    result = infer_gnn("acct-001")
    assert result["model_id"] == "synthetic-graphsage-v1"
    assert 0 <= result["risk_score"] <= 1
    assert result["graph_context"]["mode"] == "full_snapshot"
    bounded = infer_gnn("acct-001", depth=1, limit=20)
    assert bounded["graph_context"]["mode"] == "bounded_subgraph_approximation"
    assert bounded["graph_context"]["nodes_scored"] <= 20


def test_every_serving_architecture_executes_its_own_model():
    if not graph_runtime_available():
        pytest.skip("optional graph runtime is not installed")
    build_suite()
    from backend.core.serving import infer_gnn

    for architecture in ARCHITECTURES:
        result = infer_gnn("acct-001", model_id=f"synthetic-{architecture}-v1")
        assert result["model_id"] == f"synthetic-{architecture}-v1"
        assert 0 <= result["risk_score"] <= 1
