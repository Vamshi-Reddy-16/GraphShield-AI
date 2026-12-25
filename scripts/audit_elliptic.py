import json
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    base = ROOT / "data/raw/elliptic"
    features = pd.read_csv(base / "elliptic_txs_features.csv", header=None)
    edges = pd.read_csv(base / "elliptic_txs_edgelist.csv")
    classes = pd.read_csv(base / "elliptic_txs_classes.csv")
    labels = classes["class"].value_counts(dropna=False).to_dict()
    graph = nx.DiGraph()
    graph.add_nodes_from(features.iloc[:, 0].astype(int))
    graph.add_edges_from(edges[["txId1", "txId2"]].itertuples(index=False, name=None))
    report = {
        "dataset_id": "elliptic_bitcoin_pyG_mirror",
        "feature_rows": len(features),
        "feature_columns": features.shape[1],
        "edges": len(edges),
        "nodes": graph.number_of_nodes(),
        "labels": {str(k): int(v) for k, v in labels.items()},
        "unknown_labels": int((classes["class"] == "unknown").sum()),
        "time_steps": {
            "min": int(features.iloc[:, 1].min()),
            "max": int(features.iloc[:, 1].max()),
            "unique": int(features.iloc[:, 1].nunique()),
        },
        "missing_values": int(
            features.isna().sum().sum() + edges.isna().sum().sum() + classes.isna().sum().sum()
        ),
        "duplicate_feature_rows": int(features.duplicated(subset=[0]).sum()),
        "duplicate_edges": int(edges.duplicated().sum()),
        "weak_components": nx.number_weakly_connected_components(graph),
        "density": nx.density(graph),
        "license_note": "local research only; no raw/derived redistribution",
    }
    (ROOT / "reports/elliptic_data_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
