import importlib.util
import platform
import sys

packages = ["fastapi", "pandas", "numpy", "sklearn", "networkx"]
print(
    {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {p: bool(importlib.util.find_spec(p)) for p in packages},
    }
)
