import pandas as pd
import pytest

from graph.temporal import (
    build_transaction_graph,
    chronological_split,
    validate_schema,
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


def test_graph_cutoff_excludes_future_edges():
    frame = make_fixture(20)
    frame["timestamp"] = pd.to_datetime(frame.timestamp)
    cutoff = frame.timestamp.iloc[5]
    graph = build_transaction_graph(frame, cutoff)
    assert all(pd.Timestamp(d["timestamp"]) <= cutoff for _, _, d in graph.edges(data=True))


def test_duplicate_detection():
    frame = make_fixture(4)
    frame["timestamp"] = pd.to_datetime(frame.timestamp)
    frame.loc[1, "transaction_id"] = frame.loc[0, "transaction_id"]
    with pytest.raises(ValueError):
        validate_schema(frame)
