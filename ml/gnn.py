"""Optional GNN research entry point; unavailable dependencies are explicit."""


def availability():
    try:
        import torch
        import torch_geometric  # noqa: F401

        return {"available": True, "device": "mps" if torch.backends.mps.is_available() else "cpu"}
    except ImportError as exc:
        return {"available": False, "reason": str(exc), "claim": "not executed"}
