"""Acquire the public PyG Elliptic mirror for local, non-redistributive research."""

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://data.pyg.org/datasets/elliptic"
FILES = ["elliptic_txs_features.csv", "elliptic_txs_edgelist.csv", "elliptic_txs_classes.csv"]


def main():
    out = ROOT / "data/raw/elliptic"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for name in FILES:
        archive = out / (name + ".zip")
        if not archive.exists():
            urllib.request.urlretrieve(f"{BASE}/{name}.zip", archive)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        with zipfile.ZipFile(archive) as z:
            z.extractall(out)
        records.append({"file": name + ".zip", "sha256": digest, "bytes": archive.stat().st_size})
    manifest = {
        "dataset_id": "elliptic_bitcoin_pyG_mirror",
        "publisher": "Elliptic / PyTorch Geometric download mirror",
        "source_url": BASE,
        "original_paper": "https://arxiv.org/abs/1908.02591",
        "license_context": "Original Elliptic data is treated as CC BY-NC-ND 4.0 / noncommercial research only; do not redistribute raw or derived data without permission. Verify current terms before reuse.",
        "local_only": True,
        "files": records,
    }
    (ROOT / "datasets/manifests/elliptic_bitcoin.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
