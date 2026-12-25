"""Leakage-aware graph construction and bounded graph summaries."""

import networkx as nx
import pandas as pd

REQUIRED = {"transaction_id", "timestamp", "sender", "receiver", "amount", "label"}


def validate_schema(frame: pd.DataFrame) -> None:
    missing = REQUIRED.difference(frame.columns)
    if missing:
        raise ValueError("missing columns: " + ", ".join(sorted(missing)))
    if frame["transaction_id"].duplicated().any():
        raise ValueError("duplicate transaction_id values")
    if not pd.api.types.is_datetime64_any_dtype(frame["timestamp"]):
        raise ValueError("timestamp must be datetime-like")


def chronological_split(frame: pd.DataFrame, train_fraction=0.6, valid_fraction=0.2):
    ordered = frame.sort_values("timestamp").reset_index(drop=True)
    n = len(ordered)
    a, b = int(n * train_fraction), int(n * (train_fraction + valid_fraction))
    return ordered.iloc[:a].copy(), ordered.iloc[a:b].copy(), ordered.iloc[b:].copy()


def validate_split_boundaries(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame) -> None:
    ids = [set(x.transaction_id) for x in (train, valid, test)]
    if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
        raise ValueError("split transaction overlap detected")
    if not (train.timestamp.max() < valid.timestamp.min() and valid.timestamp.max() < test.timestamp.min()):
        raise ValueError("temporal split boundary violation")


def build_transaction_graph(frame: pd.DataFrame, cutoff=None) -> nx.DiGraph:
    """Build only from events at or before cutoff, preventing future-edge leakage."""
    validate_schema(frame)
    graph = nx.DiGraph()
    used = frame if cutoff is None else frame[frame.timestamp <= pd.Timestamp(cutoff)]
    for row in used.itertuples(index=False):
        graph.add_node(row.sender, entity_type="account")
        graph.add_node(row.receiver, entity_type="account")
        graph.add_edge(
            row.sender,
            row.receiver,
            transaction_id=row.transaction_id,
            amount=float(row.amount),
            timestamp=row.timestamp.isoformat(),
        )
    return graph


def assert_no_future_edges(graph: nx.Graph, cutoff) -> None:
    cutoff = pd.Timestamp(cutoff)
    if any(pd.Timestamp(d["timestamp"]) > cutoff for _, _, d in graph.edges(data=True)):
        raise ValueError("future graph edge detected")


def graph_features(frame: pd.DataFrame, cutoff=None) -> pd.DataFrame:
    """Historical sender/receiver degree and velocity features for each event."""
    validate_schema(frame)
    ordered = frame.sort_values("timestamp")
    out: list[dict] = []
    history: dict[str, list[pd.Timestamp]] = {}
    for row in ordered.itertuples(index=False):
        if cutoff is not None and row.timestamp > pd.Timestamp(cutoff):
            continue
        sender_times = history.get(row.sender, [])
        receiver_times = history.get(row.receiver, [])
        out.append(
            {
                "transaction_id": row.transaction_id,
                "sender_prior_count": len(sender_times),
                "receiver_prior_count": len(receiver_times),
                "sender_velocity_24h": sum(
                    (row.timestamp - t).total_seconds() <= 86400 for t in sender_times
                ),
                "receiver_velocity_24h": sum(
                    (row.timestamp - t).total_seconds() <= 86400 for t in receiver_times
                ),
            }
        )
        history.setdefault(row.sender, []).append(row.timestamp)
        history.setdefault(row.receiver, []).append(row.timestamp)
    return pd.DataFrame(out)


def bounded_neighbors(graph: nx.Graph, node: str, depth=1, limit=50):
    if node not in graph:
        return {"nodes": [], "edges": []}
    nodes = list(nx.single_source_shortest_path_length(graph, node, cutoff=depth).keys())[:limit]
    sub = graph.subgraph(nodes)
    return {
        "nodes": [{"id": n, **sub.nodes[n]} for n in sub.nodes],
        "edges": [{"source": a, "target": b, **d} for a, b, d in sub.edges(data=True)],
    }
