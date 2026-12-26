import pandas as pd
import pytest

from graph.repository import NetworkXRepository
from graph.temporal import (
    assert_no_future_edges,
    build_transaction_graph,
    chronological_split,
    validate_schema,
    validate_split_boundaries,
)
from ml.fixture import make_fixture


def test_fixture_schema_and_unknowns():
    frame = make_fixture()
    frame["timestamp"] = pd.to_datetime(frame.timestamp)
    validate_schema(frame)
    assert frame.synthetic.all()
    assert (frame.label == -1).sum() > 0


def test_chronological_split_has_no_overlap_in_time():
    frame = make_fixture()
    frame["timestamp"] = pd.to_datetime(frame.timestamp)
    train, valid, test = chronological_split(frame)
    assert train.timestamp.max() < valid.timestamp.min() < test.timestamp.min()
    validate_split_boundaries(train, valid, test)


def test_graph_cutoff_excludes_future_edges():
    frame = make_fixture(20)
    frame["timestamp"] = pd.to_datetime(frame.timestamp)
    cutoff = frame.timestamp.iloc[5]
    graph = build_transaction_graph(frame, cutoff)
    assert_no_future_edges(graph, cutoff)


def test_future_edge_injection_is_rejected():
    frame = make_fixture(20)
    frame["timestamp"] = pd.to_datetime(frame.timestamp)
    cutoff = frame.timestamp.iloc[5]
    graph = build_transaction_graph(frame, cutoff)
    graph.add_edge("future-a", "future-b", timestamp=(cutoff + pd.Timedelta(hours=1)).isoformat())
    with pytest.raises(ValueError, match="future graph edge"):
        assert_no_future_edges(graph, cutoff)


def test_duplicate_detection():
    frame = make_fixture(4)
    frame["timestamp"] = pd.to_datetime(frame.timestamp)
    frame.loc[1, "transaction_id"] = frame.loc[0, "transaction_id"]
    with pytest.raises(ValueError):
        validate_schema(frame)


def test_networkx_repository_ingest_and_bounded_query():
    frame = make_fixture(20)
    frame["timestamp"] = pd.to_datetime(frame.timestamp)
    repository = NetworkXRepository()
    summary = repository.ingest(frame, "synthetic_ci_fixture", cutoff=frame.timestamp.iloc[10].isoformat())
    assert summary["backend"] == "networkx"
    assert summary["edges"] <= 11
    result = repository.neighborhood("acct-001", depth=1, limit=10)
    assert result["backend"] == "networkx"
    assert len(result["nodes"]) <= 10
