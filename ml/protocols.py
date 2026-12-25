"""Explicit AMLSim evaluation protocols and immutable lineage manifests."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]


def _raw():
    base = ROOT / "data/raw/amlsim/20K_cycle200"
    nodes = pd.read_csv(base / "nodes.csv")
    edges = pd.read_csv(base / "transactions.csv")
    return nodes, edges


def audit():
    raw = ROOT / "data/raw/amlsim/20K_cycle200.tgz"
    if not raw.exists():
        result = {
            "dataset_id": "ibm_amlsim_20k_cycle200",
            "status": "not_acquired",
            "reason": "standard CI intentionally excludes restricted research downloads",
            "protocols": {"future_window": {"status": "not_evaluated"}},
        }
        (ROOT / "reports/temporal_protocol_audit.json").write_text(json.dumps(result, indent=2))
        return result
    nodes, edges = _raw()
    n = len(nodes)
    train_cut, valid_cut = np.quantile(edges.time, [0.6, 0.8])
    early_edges = edges[edges.time <= train_cut]
    first = np.full(n, np.inf)
    for col in ["sourceNodeId", "targetNodeId"]:
        first = np.minimum(
            first, edges.groupby(col).time.min().reindex(np.arange(n), fill_value=np.inf).to_numpy()
        )
    first = np.asarray(first)
    all_nodes = np.arange(n)
    tr, held = train_test_split(all_nodes, test_size=0.4, stratify=nodes.isFraud, random_state=42)
    va, te = train_test_split(
        held, test_size=0.5, stratify=nodes.isFraud.iloc[held], random_state=42
    )
    unseen_tr, unseen_held = train_test_split(
        all_nodes, test_size=0.4, random_state=42, stratify=nodes.isFraud
    )
    unseen_va, unseen_te = train_test_split(
        unseen_held, test_size=0.5, random_state=42, stratify=nodes.isFraud.iloc[unseen_held]
    )

    def counts(idx):
        return {
            "nodes": len(idx),
            "fraud": int(nodes.isFraud.iloc[idx].sum()),
            "fraud_prevalence": float(nodes.isFraud.iloc[idx].mean()),
        }

    result = {
        "dataset_id": "ibm_amlsim_20k_cycle200",
        "archive_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
        "label_timing": "not provided; isFraud is a static node label and fraudStep is simulator metadata; no operational future-label claim",
        "feature_scaling": "must fit on training mask only",
        "protocols": {
            "retrospective_transductive": {
                "status": "valid",
                "edge_cutoff": float(train_cut),
                "train": counts(tr),
                "validation": counts(va),
                "test": counts(te),
                "graph_edges": len(early_edges),
            },
            "chronological_snapshot": {
                "status": "valid_for_historical_analysis_not_future_fraud_claim",
                "train_cutoff": float(train_cut),
                "validation_cutoff": float(valid_cut),
                "edge_counts": {
                    "train": len(edges[edges.time <= train_cut]),
                    "validation_window": len(
                        edges[(edges.time > train_cut) & (edges.time <= valid_cut)]
                    ),
                    "test_window": len(edges[edges.time > valid_cut]),
                },
            },
            "inductive_unseen_node": {
                "status": "diagnostic",
                "train": counts(unseen_tr),
                "validation": counts(unseen_va),
                "test": counts(unseen_te),
                "note": "features are computed from edges through training cutoff; unseen-node masks are not used as the primary model-selection protocol",
            },
            "future_window": {
                "status": "not_evaluated",
                "reason": "dataset does not provide defensible outcome-label timestamps",
            },
        },
    }
    out = ROOT / "reports/temporal_protocol_audit.json"
    out.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
