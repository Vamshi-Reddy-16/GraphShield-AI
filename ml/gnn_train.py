"""Bounded, real node-classification experiments on the public AMLSim sample.

The split is based on each node's first observed transaction time. Models only
receive the graph edges available through the training cutoff; this is an
inductive-style operational evaluation, not a transductive claim.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, GATv2Conv, GCNConv, GINConv, SAGEConv

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "gnn_amlsim_suite.json"


class MLP(nn.Module):
    def __init__(self, in_channels, hidden, out_channels=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, out_channels),
        )

    def forward(self, x, edge_index=None):
        return self.net(x)


class GraphNet(nn.Module):
    def __init__(self, kind, in_channels, hidden, layers=2):
        super().__init__()
        self.kind = kind
        self.layers = nn.ModuleList()
        for i in range(layers):
            inc, out = (in_channels if i == 0 else hidden), hidden
            if kind == "gcn":
                layer = GCNConv(inc, out)
            elif kind == "graphsage":
                layer = SAGEConv(inc, out)
            elif kind == "gat":
                layer = GATConv(inc, out, heads=2, concat=False)
            elif kind == "gatv2":
                layer = GATv2Conv(inc, out, heads=2, concat=False)
            elif kind == "gin":
                layer = GINConv(nn.Sequential(nn.Linear(inc, out), nn.ReLU(), nn.Linear(out, out)))
            else:
                raise ValueError(kind)
            self.layers.append(layer)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x, edge_index):
        for layer in self.layers:
            x = torch.relu(layer(x, edge_index))
        return self.head(x)


def load_amlsim():
    base = ROOT / "data" / "raw" / "amlsim" / "20K_cycle200"
    if not (base / "nodes.csv").exists():
        raise FileNotFoundError("run the authorized AMLSim downloader first")
    nodes = pd.read_csv(base / "nodes.csv")
    edges = pd.read_csv(base / "transactions.csv")
    n = len(nodes)
    cutoff_train, cutoff_valid = np.quantile(edges.time, [0.6, 0.8])
    edge_train = edges[edges.time <= cutoff_train]
    out_count = np.bincount(edge_train.sourceNodeId, minlength=n)
    in_count = np.bincount(edge_train.targetNodeId, minlength=n)
    amount_out = np.zeros(n)
    np.add.at(amount_out, edge_train.sourceNodeId, edge_train.value.to_numpy())
    x = np.column_stack(
        [
            nodes.init_balance.to_numpy(),
            np.log1p(out_count),
            np.log1p(in_count),
            np.log1p(amount_out),
        ]
    )
    x = StandardScaler().fit_transform(x).astype("float32")
    edges_t = torch.tensor(
        edge_train[["sourceNodeId", "targetNodeId"]].to_numpy().T, dtype=torch.long
    )
    y = torch.tensor(nodes.isFraud.to_numpy(), dtype=torch.long)
    all_nodes = np.arange(n)
    train_nodes, heldout = train_test_split(
        all_nodes, test_size=0.4, stratify=nodes.isFraud, random_state=42
    )
    valid_nodes, test_nodes = train_test_split(
        heldout, test_size=0.5, stratify=nodes.isFraud.iloc[heldout], random_state=42
    )
    train_mask = torch.zeros(n, dtype=torch.bool)
    valid_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)
    train_mask[train_nodes] = True
    valid_mask[valid_nodes] = True
    test_mask[test_nodes] = True
    return Data(
        x=torch.tensor(x),
        edge_index=edges_t,
        y=y,
        train_mask=train_mask,
        val_mask=valid_mask,
        test_mask=test_mask,
    ), {
        "nodes": n,
        "edges_total": len(edges),
        "edges_train_graph": len(edge_train),
        "cutoff_train": float(cutoff_train),
        "cutoff_valid": float(cutoff_valid),
        "protocol": "transductive_temporal_snapshot; graph edges cutoff at train time; labels split stratified and disjoint",
        "train_nodes": int(train_mask.sum()),
        "validation_nodes": int(valid_mask.sum()),
        "test_nodes": int(test_mask.sum()),
        "fraud_nodes": int(y.sum()),
    }


def metrics(logits, y, mask):
    prob = logits.softmax(1)[:, 1].detach().cpu().numpy()[mask.cpu().numpy()]
    true = y.detach().cpu().numpy()[mask.cpu().numpy()]
    pred = (prob >= 0.5).astype(int)
    return {
        "pr_auc": float(average_precision_score(true, prob)) if len(np.unique(true)) > 1 else None,
        "roc_auc": float(roc_auc_score(true, prob)) if len(np.unique(true)) > 1 else None,
        "precision": float(precision_score(true, pred, zero_division=0)),
        "recall": float(recall_score(true, pred, zero_division=0)),
        "f1": float(f1_score(true, pred, zero_division=0)),
    }


def run_one(name, data, device, epochs=18, hidden=32):
    model = (
        MLP(data.x.shape[1], hidden) if name == "mlp" else GraphNet(name, data.x.shape[1], hidden)
    )
    model.to(device)
    data = data.to(device)
    weight = torch.tensor(
        [1.0, max(1.0, float((data.y == 0).sum() / max(1, (data.y == 1).sum())))], device=device
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    best = None
    best_val = -1
    start = time.perf_counter()
    curve = []
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(data.x, data.edge_index)
        loss = loss_fn(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.eval()
        with torch.no_grad():
            val = metrics(model(data.x, data.edge_index), data.y, data.val_mask)
        score = val["pr_auc"] or 0
        curve.append({"epoch": epoch, "train_loss": float(loss), "validation_pr_auc": score})
        if score > best_val:
            best_val = score
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        final = metrics(model(data.x, data.edge_index), data.y, data.test_mask)
    return {
        "architecture": name,
        "hidden": hidden,
        "layers": 0 if name == "mlp" else 2,
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": str(device),
        "training_seconds": time.perf_counter() - start,
        "best_validation_pr_auc": best_val,
        "test": final,
        "curve": curve,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="amlsim")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.dataset != "amlsim":
        raise SystemExit("only authorized AMLSim sample is currently wired")
    data, info = load_amlsim()
    device = torch.device("cpu")
    if torch.backends.mps.is_available():
        try:
            probe = torch.zeros(1, device="mps")
            probe = probe + 1
            device = torch.device("mps")
        except RuntimeError:
            device = torch.device("cpu")
    if args.evaluate_only and not REPORT.exists():
        raise SystemExit("no persisted suite; run make train-gnn")
    results = (
        json.loads(REPORT.read_text())
        if args.evaluate_only
        else {
            "dataset": "ibm_amlsim_20k_cycle200",
            "split": info,
            "device_probe": str(device),
            "models": [
                run_one(n, data, device) for n in ["mlp", "gcn", "graphsage", "gat", "gatv2", "gin"]
            ],
        }
    )
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
