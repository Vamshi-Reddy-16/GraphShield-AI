import json
import platform

import torch
from torch_geometric.nn import GCNConv


def main():
    edge = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
    x = torch.randn(4, 3, requires_grad=True)
    out = GCNConv(3, 2)(x, edge)
    out.square().mean().backward()
    result = {
        "architecture": platform.machine(),
        "torch": torch.__version__,
        "cpu_message_passing": "passed",
        "backward": "passed",
        "gradient_norm": float(x.grad.norm()),
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
    }
    if torch.backends.mps.is_available():
        try:
            device = torch.device("mps")
            xm = torch.randn(4, 3, device=device)
            result["mps_message_passing"] = list(
                GCNConv(3, 2).to(device)(xm, edge.to(device)).shape
            )
        except RuntimeError as exc:
            result["mps_message_passing_error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
