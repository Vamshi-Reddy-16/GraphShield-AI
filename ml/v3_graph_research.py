"""Bounded v3 structural transformer and masked graph reconstruction studies."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch_geometric.nn import GCNConv, TransformerConv

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/v3_graph_research.json"


def fixture(seed: int = 42):
    rng = np.random.default_rng(seed)
    nodes = 160
    x = torch.tensor(rng.normal(size=(nodes, 6)).astype("float32").tolist(), dtype=torch.float32)
    source = rng.integers(0, nodes, 900)
    target = rng.integers(0, nodes, 900)
    keep = source != target
    edge_index = torch.tensor(np.vstack([source[keep], target[keep]]).tolist(), dtype=torch.long)
    degree = torch.bincount(edge_index[0], minlength=nodes).float()
    y = ((x[:, 0] + 0.4 * x[:, 1] + 0.03 * degree) > 0.35).long()
    order = torch.arange(nodes)
    train, validation, test = order[:96], order[96:128], order[128:]
    return x, edge_index, y, train, validation, test


def positional_encoding(edge_index: torch.Tensor, nodes: int, dimensions: int = 4) -> torch.Tensor:
    adjacency = torch.zeros((nodes, nodes))
    adjacency[edge_index[0], edge_index[1]] = 1
    adjacency = torch.maximum(adjacency, adjacency.T)
    degree = adjacency.sum(1)
    laplacian = torch.diag(degree) - adjacency
    values, vectors = torch.linalg.eigh(laplacian)
    return vectors[:, 1 : dimensions + 1] * (1.0 / (1.0 + values[1 : dimensions + 1]))


class StructuralTransformer(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 24):
        super().__init__()
        self.projection = nn.Linear(input_dim, hidden)
        self.message = TransformerConv(hidden, hidden, heads=2, concat=False, beta=True)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x, edge_index):
        hidden = self.projection(x).relu()
        hidden = self.norm(hidden + self.message(hidden, edge_index).relu())
        return self.head(hidden), hidden


class MaskedReconstruction(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 20):
        super().__init__()
        self.encoder = GCNConv(input_dim, hidden)
        self.decoder = nn.Linear(hidden, input_dim)

    def forward(self, x, edge_index):
        hidden = self.encoder(x, edge_index).relu()
        return self.decoder(hidden), hidden


def run(epochs: int = 10) -> dict:
    torch.manual_seed(42)
    x, edge_index, y, train, validation, test = fixture()
    encoded = torch.cat([x, positional_encoding(edge_index, x.size(0))], dim=1)
    transformer = StructuralTransformer(encoded.size(1))
    optimizer = torch.optim.AdamW(transformer.parameters(), lr=0.01)
    started = time.perf_counter()
    best = (-1.0, None)
    for _ in range(epochs):
        optimizer.zero_grad()
        logits, _ = transformer(encoded, edge_index)
        loss = nn.CrossEntropyLoss()(logits[train], y[train])
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            probability = logits.softmax(1)[:, 1]
            validation_ap = average_precision_score(y[validation].tolist(), probability[validation].tolist())
        if validation_ap > best[0]:
            best = (float(validation_ap), {key: value.detach().clone() for key, value in transformer.state_dict().items()})
    transformer.load_state_dict(best[1])
    with torch.no_grad():
        logits, _ = transformer(encoded, edge_index)
        transformer_ap = float(average_precision_score(y[test].tolist(), logits.softmax(1)[test, 1].tolist()))

    reconstruction = MaskedReconstruction(x.size(1))
    optimizer = torch.optim.Adam(reconstruction.parameters(), lr=0.01)
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[train[::3], 0] = True
    for _ in range(epochs):
        optimizer.zero_grad()
        reconstructed, _ = reconstruction(x.masked_fill(mask, 0), edge_index)
        loss = nn.functional.mse_loss(reconstructed[mask], x[mask])
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        _, embeddings = reconstruction(x, edge_index)
    probe = nn.Linear(embeddings.size(1), 2)
    probe_optimizer = torch.optim.Adam(probe.parameters(), lr=0.02)
    for _ in range(epochs):
        probe_optimizer.zero_grad()
        probe_loss = nn.CrossEntropyLoss()(probe(embeddings.detach())[train], y[train])
        probe_loss.backward()
        probe_optimizer.step()
    with torch.no_grad():
        probe_probability = probe(embeddings).softmax(1)[:, 1]
    reconstruction_ap = float(average_precision_score(y[test].tolist(), probe_probability[test].tolist()))
    result = {
        "dataset": "synthetic_v3_structural_graph_fixture",
        "nodes": int(x.size(0)),
        "edges": int(edge_index.size(1)),
        "protocol": "chronological node split; positional encodings computed only on the synthetic training graph fixture; bounded retrospective research",
        "structural_transformer": {"architecture": "custom TransformerConv with Laplacian positional encoding", "parameters": sum(p.numel() for p in transformer.parameters()), "best_validation_average_precision": best[0], "test_average_precision": transformer_ap},
        "masked_reconstruction": {"architecture": "GCN encoder plus masked feature decoder", "test_average_precision_linear_probe": reconstruction_ap},
        "training_seconds": time.perf_counter() - started,
        "limitations": "Custom bounded research models; not an official GraphGPS or Graphormer implementation and not an operational future-fraud forecast.",
    }
    REPORT.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
