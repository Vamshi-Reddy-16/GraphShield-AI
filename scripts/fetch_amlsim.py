"""Download and verify the small public AMLSim sample; no authentication bypass."""

import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/IBM-Labs/AMLSim/raw/master/sample/20K_cycle200.tgz"
EXPECTED = "da85ffd26f2c0a082f69b038a9bb5ebd2b6e9c0df15707381aeddcfcb572ae20"


def main():
    out = ROOT / "data/raw/amlsim/20K_cycle200.tgz"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        with urllib.request.urlopen(URL) as source, out.open("wb") as dest:
            shutil.copyfileobj(source, dest)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise SystemExit(f"checksum mismatch: {digest}")
    with tarfile.open(out) as archive:
        for member in archive.getmembers():
            target = (out.parent / member.name).resolve()
            if not str(target).startswith(str(out.parent.resolve())):
                raise SystemExit("unsafe archive path")
        archive.extractall(out.parent)
    print({"path": str(out), "sha256": digest, "status": "verified"})


if __name__ == "__main__":
    main()
