import importlib.util
import platform
import shutil
import sys
from pathlib import Path

packages = ["fastapi", "pandas", "numpy", "sklearn", "networkx", "mlflow", "dvc", "torch"]
commands = {name: bool(shutil.which(name)) for name in ["git", "node", "docker", "redis-server", "playwright"]}
root = Path(__file__).resolve().parents[1]
device = {"mps_available": False, "mps_probe": "not_attempted"}
if importlib.util.find_spec("torch"):
    import torch

    device["mps_available"] = bool(torch.backends.mps.is_available())
    try:
        if device["mps_available"]:
            torch.zeros(1, device="mps") + 1
            device["mps_probe"] = "passed"
        else:
            device["mps_probe"] = "unavailable"
    except RuntimeError as exc:
        device["mps_probe"] = f"failed: {type(exc).__name__}"
print(
    {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {p: bool(importlib.util.find_spec(p)) for p in packages},
        "commands": commands,
        "device": device,
        "datasets": {
            "synthetic_fixture": (root / "data/synthetic_ci_fixture.csv").exists(),
            "amlsim_raw_present": (root / "data/raw/amlsim/20K_cycle200/nodes.csv").exists(),
            "elliptic_raw_present": (root / "data/raw/elliptic/elliptic_txs_features.csv").exists(),
        },
    }
)
