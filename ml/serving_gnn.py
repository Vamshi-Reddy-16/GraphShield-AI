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
    from torch_geometric.nn import SAGEConv
except ImportError:  # pragma: no cover - exercised in minimal installations
    torch = None
    nn = None
    SAGEConv = None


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
    return torch is not None and SAGEConv is not None

