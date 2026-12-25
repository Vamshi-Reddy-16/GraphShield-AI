"""Bounded real training for advanced PyG message-passing architectures."""

import argparse
import json
import time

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
from torch_geometric.nn import APPNP, GCNConv, JumpingKnowledge, NNConv, PNAConv, TransformerConv
from torch_geometric.utils import degree

from ml.gnn_train import ROOT

REPORT = ROOT / "reports/gnn_advanced_suite.json"


class AdvancedNet(nn.Module):
    def __init__(self, kind, in_channels, hidden, edge_dim, deg):
        super().__init__()
        self.kind = kind
        self.norms = nn.ModuleList()
        self.layers = nn.ModuleList()
        if kind == "appnp":
            self.pre = nn.Sequential(
                nn.Linear(in_channels, hidden), nn.ReLU(), nn.Linear(hidden, 2)
            )
            self.prop = APPNP(K=10, alpha=0.1)
        elif kind == "residual_gcn":
            for i in range(3):
                self.layers.append(GCNConv(in_channels if i == 0 else hidden, hidden))
                self.norms.append(nn.LayerNorm(hidden))
                self.head = nn.Linear(hidden, 2)
        elif kind == "jk":
            for i in range(3):
                self.layers.append(GCNConv(in_channels if i == 0 else hidden, hidden))
                self.norms.append(nn.LayerNorm(hidden))
                self.jk = JumpingKnowledge("cat", channels=hidden, num_layers=3)
                self.head = nn.Linear(hidden * 3, 2)
        elif kind == "transformer":
            for i in range(2):
                self.layers.append(
                    TransformerConv(
                        in_channels if i == 0 else hidden,
                        hidden,
                        heads=2,
                        concat=False,
                        edge_dim=edge_dim,
                    )
                )
                self.norms.append(nn.LayerNorm(hidden))
                self.head = nn.Linear(hidden, 2)
        elif kind == "edge_aware":
            for i in range(2):
                self.layers.append(
                    NNConv(
                        in_channels if i == 0 else hidden,
                        hidden,
                        nn.Sequential(
                            nn.Linear(edge_dim, (in_channels if i == 0 else hidden) * hidden),
                            nn.ReLU(),
                            nn.Linear(
                                (in_channels if i == 0 else hidden) * hidden,
                                (in_channels if i == 0 else hidden) * hidden,
                            ),
                        ),
                    )
                )
                self.norms.append(nn.LayerNorm(hidden))
                self.head = nn.Linear(hidden, 2)
        elif kind == "pna":
            for i in range(2):
                self.layers.append(
                    PNAConv(
                        in_channels if i == 0 else hidden,
                        hidden,
                        aggregators=["mean", "min", "max", "std"],
                        scalers=["identity", "amplification", "attenuation"],
                        deg=deg,
                        edge_dim=edge_dim,
                    )
                )
                self.norms.append(nn.LayerNorm(hidden))
                self.head = nn.Linear(hidden, 2)
        else:
            raise ValueError(kind)

    def forward(self, x, edge_index, edge_attr):
        if self.kind == "appnp":
            return self.pre(x) if edge_index is None else self._appnp(x, edge_index)
        states = []
        for i, layer in enumerate(self.layers):
            if self.kind in ("transformer", "edge_aware", "pna"):
                x = layer(x, edge_index, edge_attr)
            else:
                x = layer(x, edge_index)
            x = self.norms[i](x)
            x = torch.relu(x)
            states.append(x)
            if self.kind == "residual_gcn" and i > 0:
                x = x + states[i - 1]
        return self.head(self.jk(states) if self.kind == "jk" else x)

    def _appnp(self, x, edge_index):
        logits = self.pre(x)
        return torch.cat(
            [self.prop(logits[:, :1], edge_index), self.prop(logits[:, 1:], edge_index)], dim=1
        )


def load_data():
    base = ROOT / "data/raw/amlsim/20K_cycle200"
    nodes = pd.read_csv(base / "nodes.csv")
    edges = pd.read_csv(base / "transactions.csv")
    n = len(nodes)
    cutoff = float(np.quantile(edges.time, 0.6))
    edge_df = edges[edges.time <= cutoff].copy()
    out = np.bincount(edge_df.sourceNodeId, minlength=n)
    inc = np.bincount(edge_df.targetNodeId, minlength=n)
    amount = np.zeros(n)
    np.add.at(amount, edge_df.sourceNodeId, edge_df.value.to_numpy())
    raw = np.column_stack(
        [nodes.init_balance.to_numpy(), np.log1p(out), np.log1p(inc), np.log1p(amount)]
    )
    all_nodes = np.arange(n)
    tr, ho = train_test_split(all_nodes, test_size=0.4, stratify=nodes.isFraud, random_state=42)
    va, te = train_test_split(ho, test_size=0.5, stratify=nodes.isFraud.iloc[ho], random_state=42)
    scaler = StandardScaler().fit(raw[tr])
    x = torch.tensor(scaler.transform(raw).astype("float32"))
    edge_index = torch.tensor(
        edge_df[["sourceNodeId", "targetNodeId"]].to_numpy().T, dtype=torch.long
    )
    edge_scaler = StandardScaler().fit(np.log1p(edge_df[["value"]].to_numpy()))
    edge_attr = torch.tensor(
        edge_scaler.transform(np.log1p(edge_df[["value"]].to_numpy())).astype("float32")
    )
    y = torch.tensor(nodes.isFraud.to_numpy(), dtype=torch.long)
    masks = []
    for idx in [tr, va, te]:
        mask = torch.zeros(n, dtype=torch.bool)
        mask[idx] = True
        masks.append(mask)
    deg = torch.bincount(
        degree(edge_index[1], num_nodes=n).long(),
        minlength=int(degree(edge_index[1], num_nodes=n).max()) + 1,
    )
    return (
        Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=y,
            train_mask=masks[0],
            val_mask=masks[1],
            test_mask=masks[2],
        ),
        {
            "dataset": "ibm_amlsim_20k_cycle200",
            "protocol": "transductive temporal snapshot; graph cutoff 84; StandardScaler fit on training node mask only",
            "cutoff": cutoff,
            "nodes": n,
            "edges": len(edge_df),
            "train_nodes": len(tr),
            "validation_nodes": len(va),
            "test_nodes": len(te),
            "fraud_nodes": int(y.sum()),
        },
        deg,
    )


def metric(logits, y, mask):
    p = logits.softmax(1)[:, 1].detach().cpu().numpy()[mask.cpu().numpy()]
    t = y.detach().cpu().numpy()[mask.cpu().numpy()]
    z = (p >= 0.5).astype(int)
    return {
        "pr_auc": float(average_precision_score(t, p)),
        "roc_auc": float(roc_auc_score(t, p)),
        "precision": float(precision_score(t, z, zero_division=0)),
        "recall": float(recall_score(t, z, zero_division=0)),
        "f1": float(f1_score(t, z, zero_division=0)),
    }


def run(name, data, deg, epochs, seed):
    torch.manual_seed(seed)
    device = torch.device("cpu")
    model = AdvancedNet(name, data.x.shape[1], 32, data.edge_attr.shape[1], deg).to(device)
    data = data.to(device)
    w = torch.tensor([1.0, float((data.y == 0).sum() / max(1, (data.y == 1).sum()))])
    opt = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=3, factor=0.5)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    best = -1
    state = None
    curve = []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(data.x, data.edge_index, data.edge_attr)
        loss = loss_fn(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.eval()
        with torch.no_grad():
            val = metric(model(data.x, data.edge_index, data.edge_attr), data.y, data.val_mask)
        sched.step(val["pr_auc"])
        curve.append({"epoch": epoch, "loss": float(loss), "validation_pr_auc": val["pr_auc"]})
        if val["pr_auc"] > best:
            best = val["pr_auc"]
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        test = metric(model(data.x, data.edge_index, data.edge_attr), data.y, data.test_mask)
    return {
        "architecture": name,
        "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": "cpu",
        "training_seconds": time.perf_counter() - start,
        "best_validation_pr_auc": best,
        "test": test,
        "curve": curve,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seeds", type=int, default=1)
    args = p.parse_args()
    data, info, deg = load_data()
    names = ["appnp", "residual_gcn", "jk", "transformer", "edge_aware", "pna"]
    models = [run(n, data, deg, args.epochs, 42 + s) for s in range(args.seeds) for n in names]
    result = {
        "dataset": info,
        "models": models,
        "negative_findings": [
            "MPS graph execution is not used when host runtime rejects it; CPU is the measured device"
        ],
        "architecture_scope": names,
    }
    REPORT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
