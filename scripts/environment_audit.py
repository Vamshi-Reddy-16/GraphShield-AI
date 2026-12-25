import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main():
    result = {
        "python": sys.version,
        "architecture": platform.machine(),
        "platform": platform.platform(),
        "disk_free_bytes": shutil.disk_usage(".").free,
        "packages": {
            p: version(p)
            for p in [
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "networkx",
                "torch",
                "torch-geometric",
                "xgboost",
                "lightgbm",
                "catboost",
                "optuna",
            ]
        },
    }
    try:
        import torch

        result["torch"] = {
            "version": torch.__version__,
            "mps_built": torch.backends.mps.is_built(),
            "mps_available": torch.backends.mps.is_available(),
        }
    except (ImportError, RuntimeError) as exc:
        result["torch_error"] = f"{type(exc).__name__}: {exc}"
    try:
        result["macos_version"] = subprocess.check_output(
            ["sw_vers", "-productVersion"], text=True
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        result["macos_version_error"] = str(exc)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
