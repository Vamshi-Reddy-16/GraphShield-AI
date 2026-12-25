"""Bounded snapshot-GNN plus GRU experiment on AMLSim.

This is a retrospective temporal representation experiment. AMLSim does not
provide defensible fraud-outcome timestamps, so it is not presented as future
fraud prediction.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch_geometric.nn import SAGEConv

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/temporal_gnn_amlsim.json"


class SnapshotGRU(nn.Module):
    def __init__(self, width: int, hidden: int = 32):
        super().__init__()
        self.encoder = SAGEConv(width, hidden)
        self.temporal = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, features, edges):
        states = []
        for x, edge_index in zip(features, edges):
            states.append(torch.relu(self.encoder(x, edge_index)))
        sequence = torch.stack(states, dim=1)
        output, _ = self.temporal(sequence)
        return self.head(output[:, -1, :])


def load_snapshots():
    base = ROOT / "data/raw/amlsim/20K_cycle200"
    nodes = pd.read_csv(base / "nodes.csv")
    tx = pd.read_csv(base / "transactions.csv")
    n = len(nodes)
    cutoffs = np.quantile(tx.time, [0.4, 0.6, 0.8]).tolist()
    train_edges = tx[tx.time <= cutoffs[1]]
    train_nodes, heldout = train_test_split(np.arange(n), test_size=0.4, stratify=nodes.isFraud, random_state=42)
    valid_nodes, test_nodes = train_test_split(heldout, test_size=0.5, stratify=nodes.isFraud.iloc[heldout], random_state=42)
    masks = []
    for indices in (train_nodes, valid_nodes, test_nodes):
        mask = torch.zeros(n, dtype=torch.bool)
        mask[indices] = True
        masks.append(mask)
    features = []
    edges = []
    for cutoff in cutoffs:
        current = tx[tx.time <= cutoff]
        outgoing = np.bincount(current.sourceNodeId, minlength=n)
        incoming = np.bincount(current.targetNodeId, minlength=n)
        amount = np.zeros(n)
        np.add.at(amount, current.sourceNodeId, current.value.to_numpy())
        raw = np.column_stack([nodes.init_balance.to_numpy(), np.log1p(outgoing), np.log1p(incoming), np.log1p(amount)])
        scaler = StandardScaler().fit(raw[train_nodes])
        features.append(torch.tensor(scaler.transform(raw).astype("float32")))
        edges.append(torch.tensor(current[["sourceNodeId", "targetNodeId"]].to_numpy().T, dtype=torch.long))
    return features, edges, torch.tensor(nodes.isFraud.to_numpy(), dtype=torch.long), masks, cutoffs, len(tx), len(train_edges)


def scores(logits, y, mask):
    probability = logits.softmax(dim=1)[:, 1][mask].detach().numpy()
    truth = y[mask].numpy()
    return {"pr_auc": float(average_precision_score(truth, probability)), "roc_auc": float(roc_auc_score(truth, probability))}


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    features, edges, y, masks, cutoffs, all_edges, train_edges = load_snapshots()
    model = SnapshotGRU(features[0].shape[1])
    weight = torch.tensor([1.0, float((y == 0).sum() / max(1, (y == 1).sum()))])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    best_state = None
    best_validation = -1.0
    curve = []
    start = time.perf_counter()
    for epoch in range(1, 9):
        model.train()
        optimizer.zero_grad()
        logits = model(features, edges)
        loss = loss_fn(logits[masks[0]], y[masks[0]])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            validation = scores(model(features, edges), y, masks[1])
        curve.append({"epoch": epoch, "train_loss": float(loss), "validation_pr_auc": validation["pr_auc"]})
        if validation["pr_auc"] > best_validation:
            best_validation = validation["pr_auc"]
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(features, edges)
    report = {
        "dataset": "ibm_amlsim_20k_cycle200",
        "protocol": "retrospective snapshot representation learning; no defensible fraud-outcome timestamps; no operational future-prediction claim",
        "cutoffs": cutoffs,
        "all_transaction_edges": all_edges,
        "training_context_edges_at_second_cutoff": train_edges,
        "device": "cpu",
        "architecture": "three historical SAGE snapshots followed by shared GRU and classifier head",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "training_seconds": time.perf_counter() - start,
        "best_validation_pr_auc": best_validation,
        "test": scores(logits, y, masks[2]),
        "curve": curve,
    }
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
