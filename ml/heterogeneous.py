"""Bounded heterogeneous GNN experiment on an explicitly synthetic fixture."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/heterogeneous_synthetic.json"


def fixture() -> HeteroData:
    torch.manual_seed(42)
    data = HeteroData()
    data["account"].x = torch.randn(24, 8)
    data["merchant"].x = torch.randn(8, 8)
    data["transaction"].x = torch.randn(40, 8)
    data["transaction"].y = (data["transaction"].x[:, 0] + data["transaction"].x[:, 1] > 0.7).long()
    data["account", "SENT", "transaction"].edge_index = torch.stack([torch.arange(40) % 24, torch.arange(40)])
    data["transaction", "RECEIVED", "merchant"].edge_index = torch.stack([torch.arange(40), torch.arange(40) % 8])
    data["transaction"].train_mask = torch.arange(40) < 24
    data["transaction"].test_mask = ~data["transaction"].train_mask
    return data


class HeteroSAGE(nn.Module):
    def __init__(self, hidden: int = 16):
        super().__init__()
        self.project = nn.ModuleDict({kind: nn.Linear(8, hidden) for kind in ("account", "merchant", "transaction")})
        self.conv = HeteroConv({edge: SAGEConv((-1, -1), hidden) for edge in [("account", "SENT", "transaction"), ("transaction", "RECEIVED", "merchant")]}, aggr="mean")
        self.head = nn.Linear(hidden, 2)

    def forward(self, x_dict, edge_index_dict):
        projected = {kind: layer(x_dict[kind]).relu() for kind, layer in self.project.items()}
        messages = self.conv(projected, edge_index_dict)
        return self.head(messages["transaction"])


def run(epochs: int = 12) -> dict:
    data = fixture()
    model = HeteroSAGE()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    started = time.perf_counter()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(data.x_dict, data.edge_index_dict)
        loss = nn.CrossEntropyLoss()(logits[data["transaction"].train_mask], data["transaction"].y[data["transaction"].train_mask])
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        probability = model(data.x_dict, data.edge_index_dict).softmax(1)[:, 1]
    mask = data["transaction"].test_mask
    result = {"dataset": "synthetic_heterogeneous_financial_fixture", "entities": {k: int(v.num_nodes) for k, v in data.node_items()}, "relations": [str(k) for k in data.edge_types], "architecture": "heterogeneous_SAGE", "parameters": sum(p.numel() for p in model.parameters()), "epochs": epochs, "training_seconds": time.perf_counter() - started, "test_average_precision": float(average_precision_score(data["transaction"].y[mask].detach().cpu().tolist(), probability[mask].detach().cpu().tolist())), "limitations": "Synthetic entity and relation types only; not an AMLSim or Elliptic result."}
    REPORT.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
