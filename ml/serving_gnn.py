"""Small, safe-to-load GNN used by the synthetic serving demonstration.

The model is intentionally kept separate from research experiment classes.  Its
artifact contains only a state dictionary and a JSON contract; it never loads an
arbitrary executable object or pickle supplied by an API caller.
"""

from __future__ import annotations

from typing import Any

try:  # Optional graph runtime: the core API remains usable without it.
    import torch
    from torch import nn
    from torch_geometric.nn import GATv2Conv, GCNConv, PNAConv, SAGEConv, TransformerConv
except ImportError:  # pragma: no cover - exercised in minimal installations
    torch = None
    nn = None
    SAGEConv = None
    GCNConv = GATv2Conv = PNAConv = TransformerConv = None


if nn is not None:

    class ServingGraphSAGE(nn.Module):
        """Two-layer GraphSAGE classifier for the bounded synthetic fixture."""

        def __init__(self, in_channels: int, hidden_channels: int = 16):
            super().__init__()
            self.conv1 = SAGEConv(in_channels, hidden_channels)
            self.conv2 = SAGEConv(hidden_channels, hidden_channels)
            self.head = nn.Linear(hidden_channels, 2)

        def forward(self, x, edge_index):
            x = self.conv1(x, edge_index).relu()
            x = self.conv2(x, edge_index).relu()
            return self.head(x)

else:

    class ServingGraphSAGE:  # pragma: no cover - only used for a clear error
        def __init__(self, *_args: Any, **_kwargs: Any):
            raise RuntimeError("PyTorch and PyTorch Geometric are required for GNN serving")


def graph_runtime_available() -> bool:
    return torch is not None and SAGEConv is not None and GCNConv is not None


def create_serving_model(architecture: str, in_channels: int, hidden_channels: int, *, degree_histogram=None):
    """Create only registered architectures; callers must select explicitly."""
    if not graph_runtime_available():
        raise RuntimeError("PyTorch and PyTorch Geometric are required for GNN serving")
    name = architecture.lower()
    if name == "graphsage":
        return ServingGraphSAGE(in_channels, hidden_channels)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            if name == "gcn":
                self.layer1 = GCNConv(in_channels, hidden_channels)
                self.layer2 = GCNConv(hidden_channels, hidden_channels)
            elif name == "gatv2":
                self.layer1 = GATv2Conv(in_channels, hidden_channels, heads=2, concat=False)
                self.layer2 = GATv2Conv(hidden_channels, hidden_channels, heads=2, concat=False)
            elif name == "pna":
                if degree_histogram is None:
                    raise ValueError("PNA requires training degree statistics")
                degree = torch.tensor(degree_histogram, dtype=torch.long)
                self.layer1 = PNAConv(
                    in_channels, hidden_channels,
                    aggregators=["mean", "min", "max", "std"],
                    scalers=["identity", "amplification", "attenuation"],
                    deg=degree,
                )
                self.layer2 = PNAConv(
                    hidden_channels, hidden_channels,
                    aggregators=["mean", "min", "max", "std"],
                    scalers=["identity", "amplification", "attenuation"],
                    deg=degree,
                )
            elif name == "transformerconv":
                self.layer1 = TransformerConv(in_channels, hidden_channels, heads=2, concat=False, edge_dim=1)
                self.layer2 = TransformerConv(hidden_channels, hidden_channels, heads=2, concat=False, edge_dim=1)
            else:
                raise ValueError(f"unsupported serving architecture: {architecture}")
            self.head = nn.Linear(hidden_channels, 2)

        def forward(self, x, edge_index, edge_attr=None):
            if name == "pna":
                x = self.layer1(x, edge_index).relu()
                x = self.layer2(x, edge_index).relu()
            elif name == "transformerconv":
                if edge_attr is None:
                    edge_attr = torch.zeros((edge_index.shape[1], 1), dtype=x.dtype, device=x.device)
                x = self.layer1(x, edge_index, edge_attr).relu()
                x = self.layer2(x, edge_index, edge_attr).relu()
            else:
                x = self.layer1(x, edge_index).relu()
                x = self.layer2(x, edge_index).relu()
            return self.head(x)

    return Model()

