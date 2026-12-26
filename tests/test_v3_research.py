import json

import pytest

from ml.link_prediction import run as run_link_prediction


def test_synthetic_link_prediction_protocol_and_metrics(tmp_path, monkeypatch):
    from ml import link_prediction

    monkeypatch.setattr(link_prediction, "REPORT", tmp_path / "link.json")
    result = run_link_prediction()
    assert result["train_edges"] > 0
    assert result["test_positive_edges"] == result["test_negative_edges"]
    assert 0 <= result["average_precision"] <= 1
    assert json.loads((tmp_path / "link.json").read_text())["task"] == "historical_link_prediction"


def test_synthetic_heterogeneous_gnn_protocol(tmp_path, monkeypatch):
    pytest.importorskip("torch_geometric")
    from ml import heterogeneous

    monkeypatch.setattr(heterogeneous, "REPORT", tmp_path / "hetero.json")
    result = heterogeneous.run(epochs=2)
    assert result["entities"]["account"] == 24
    assert result["architecture"] == "heterogeneous_SAGE"
    assert 0 <= result["test_average_precision"] <= 1


def test_structural_transformer_and_masked_reconstruction(tmp_path, monkeypatch):
    pytest.importorskip("torch_geometric")
    from ml import v3_graph_research

    monkeypatch.setattr(v3_graph_research, "REPORT", tmp_path / "v3.json")
    result = v3_graph_research.run(epochs=2)
    assert result["nodes"] == 160
    assert result["structural_transformer"]["parameters"] > 0
    assert 0 <= result["masked_reconstruction"]["test_average_precision_linear_probe"] <= 1
