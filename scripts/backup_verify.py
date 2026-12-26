"""Non-destructive SQLite backup and restore verification for synthetic data."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

from backend.core.storage import DB_PATH, connect


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(output: Path) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    source = connect()
    source.execute("PRAGMA wal_checkpoint(FULL)")
    destination = sqlite3.connect(output)
    source.backup(destination)
    destination.commit()
    destination.close()
    source.close()

    restored = sqlite3.connect(output)
    integrity = restored.execute("PRAGMA integrity_check").fetchone()[0]
    foreign_keys = restored.execute("PRAGMA foreign_key_check").fetchall()
    tables = [row[0] for row in restored.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    counts = {table: restored.execute(f' SELECT COUNT(*) FROM "{table}"').fetchone()[0] for table in tables}
    restored.close()
    if integrity != "ok" or foreign_keys:
        raise RuntimeError(f"backup verification failed: integrity={integrity}, foreign_keys={foreign_keys}")
    return {"source": str(DB_PATH), "backup": str(output), "sha256": checksum(output), "integrity": integrity, "foreign_key_errors": len(foreign_keys), "table_counts": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("/tmp/graphshield.sqlite3.backup"))
    args = parser.parse_args()
    print(json.dumps(verify(args.output), indent=2))
