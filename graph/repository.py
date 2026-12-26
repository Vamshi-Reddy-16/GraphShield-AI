"""Governed graph repository interfaces with a NetworkX fallback and optional Neo4j."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

import pandas as pd

from graph.temporal import bounded_neighbors, build_transaction_graph


class GraphRepository(Protocol):
    backend: str

    def ingest(self, frame: pd.DataFrame, dataset_id: str, cutoff: str | None = None) -> dict: ...

    def neighborhood(self, node_id: str, depth: int = 1, limit: int = 50) -> dict: ...


@dataclass
class NetworkXRepository:
    backend: str = "networkx"

    def __post_init__(self):
        self._graph = None
        self._dataset_id = None
        self._cutoff = None

    def ingest(self, frame: pd.DataFrame, dataset_id: str, cutoff: str | None = None) -> dict:
        self._graph = build_transaction_graph(frame, cutoff=cutoff)
        self._dataset_id = dataset_id
        self._cutoff = cutoff
        return {
            "backend": self.backend,
            "dataset_id": dataset_id,
            "cutoff": cutoff,
            "nodes": self._graph.number_of_nodes(),
            "edges": self._graph.number_of_edges(),
        }

    def neighborhood(self, node_id: str, depth: int = 1, limit: int = 50) -> dict:
        if self._graph is None:
            raise RuntimeError("graph has not been ingested")
        result = bounded_neighbors(self._graph, node_id, depth=depth, limit=limit)
        result["backend"] = self.backend
        result["dataset_id"] = self._dataset_id
        result["observation_cutoff"] = self._cutoff
        return result


class Neo4jRepository:
    """Optional Neo4j adapter; all queries are fixed and parameterized."""

    backend = "neo4j"

    def __init__(self, uri: str, user: str, password: str):
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:  # pragma: no cover - optional integration
            raise RuntimeError("Neo4j driver unavailable; install the optional graph database extra") from exc
        self._driver = GraphDatabase.driver(uri, auth=(user, password))
        with self._driver.session() as session:
            session.run("CREATE CONSTRAINT account_id IF NOT EXISTS FOR (a:Account) REQUIRE a.id IS UNIQUE")
            session.run("CREATE CONSTRAINT transaction_id IF NOT EXISTS FOR (t:Transaction) REQUIRE t.id IS UNIQUE")

    def close(self):
        self._driver.close()

    def ingest(self, frame: pd.DataFrame, dataset_id: str, cutoff: str | None = None) -> dict:
        records = []
        for row in frame.itertuples(index=False):
            if cutoff and row.timestamp > pd.Timestamp(cutoff):
                continue
            records.append({
                "transaction_id": str(row.transaction_id),
                "sender": str(row.sender),
                "receiver": str(row.receiver),
                "amount": float(row.amount),
                "timestamp": row.timestamp.isoformat(),
                "dataset_id": dataset_id,
            })
        query = (
            "UNWIND $records AS r "
            "MERGE (s:Account {id:r.sender}) "
            "MERGE (t:Transaction {id:r.transaction_id}) "
            "SET t.amount=r.amount, t.timestamp=r.timestamp, t.dataset_id=r.dataset_id "
            "MERGE (u:Account {id:r.receiver}) "
            "MERGE (s)-[:SENT {dataset_id:r.dataset_id}]->(t) "
            "MERGE (t)-[:RECEIVED {dataset_id:r.dataset_id}]->(u)"
        )
        with self._driver.session() as session:
            session.run(query, records=records).consume()
        return {"backend": self.backend, "dataset_id": dataset_id, "cutoff": cutoff, "edges": len(records)}

    def neighborhood(self, node_id: str, depth: int = 1, limit: int = 50) -> dict:
        # Neo4j does not accept a parameter inside a variable-length pattern;
        # depth is validated by the API and selected from these fixed queries.
        pattern = "[*1..1]" if depth <= 1 else "[*1..2]"
        query = f"MATCH p=(n {{id:$node_id}})-{pattern}-(m) RETURN DISTINCT m.id AS id LIMIT $limit"
        with self._driver.session() as session:
            rows = session.run(query, node_id=node_id, limit=limit)
            nodes = [{"id": row["id"]} for row in rows]
        return {"backend": self.backend, "nodes": nodes, "edges": []}


def configured_repository() -> GraphRepository:
    if os.getenv("GRAPHSHIELD_GRAPH_BACKEND", "networkx").lower() != "neo4j":
        return NetworkXRepository()
    return Neo4jRepository(
        os.getenv("GRAPHSHIELD_NEO4J_URI", "bolt://127.0.0.1:7687"),
        os.getenv("GRAPHSHIELD_NEO4J_USER", "neo4j"),
        os.getenv("GRAPHSHIELD_NEO4J_PASSWORD", ""),
    )

