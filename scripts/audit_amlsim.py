import hashlib
import json
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    base = ROOT / "data/raw/amlsim/20K_cycle200"
    nodes = pd.read_csv(base / "nodes.csv")
    edges = pd.read_csv(base / "transactions.csv")
    g = nx.DiGraph()
    g.add_nodes_from(nodes.nodeid)
    g.add_edges_from(edges[["sourceNodeId", "targetNodeId"]].itertuples(index=False, name=None))
    report = {
        "dataset_id": "ibm_amlsim_20k_cycle200",
        "source_archive_sha256": hashlib.sha256(
            (ROOT / "data/raw/amlsim/20K_cycle200.tgz").read_bytes()
        ).hexdigest(),
        "nodes": len(nodes),
        "edges": len(edges),
        "node_features": list(nodes.columns),
        "edge_features": list(edges.columns),
        "fraud_nodes": int(nodes.isFraud.sum()),
        "nonfraud_nodes": int((nodes.isFraud == 0).sum()),
        "unknown_labels": 0,
        "timestamp_min": int(edges.time.min()),
        "timestamp_max": int(edges.time.max()),
        "missing_values": int(nodes.isna().sum().sum() + edges.isna().sum().sum()),
        "duplicate_node_ids": int(nodes.nodeid.duplicated().sum()),
        "duplicate_edges": int(edges.duplicated().sum()),
        "weak_components": nx.number_weakly_connected_components(g),
        "density": nx.density(g),
        "category": "synthetic_simulation",
        "license_note": "AMLSim repository Apache-2.0; sample is generated virtual-world data",
    }
    path = ROOT / "reports" / "amlsim_data_audit.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
