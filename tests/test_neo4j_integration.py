import os

import pandas as pd
import pytest

from graph.repository import Neo4jRepository
from ml.fixture import make_fixture

pytestmark = pytest.mark.skipif(not os.getenv("GRAPHSHIELD_NEO4J_URI"), reason="Neo4j service not configured")


def test_neo4j_ingest_is_idempotent_and_bounded():
    repository = Neo4jRepository(
        os.getenv("GRAPHSHIELD_NEO4J_URI", "bolt://127.0.0.1:7687"),
        os.getenv("GRAPHSHIELD_NEO4J_USER", "neo4j"),
        os.getenv("GRAPHSHIELD_NEO4J_PASSWORD", "test-password-123"),
    )
    try:
        frame = make_fixture(24)
        frame["timestamp"] = pd.to_datetime(frame.timestamp)
        first = repository.ingest(frame, "neo4j-test", cutoff=frame.timestamp.iloc[15].isoformat())
        second = repository.ingest(frame, "neo4j-test", cutoff=frame.timestamp.iloc[15].isoformat())
        assert first["edges"] == second["edges"]
        result = repository.neighborhood("acct-001", depth=1, limit=10)
        assert result["backend"] == "neo4j"
        assert len(result["nodes"]) <= 10
    finally:
        repository.close()
