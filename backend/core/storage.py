import sqlite3
from datetime import datetime, timezone

from backend.core.config import ROOT

DB_PATH = ROOT / "data" / "graphshield.sqlite3"


def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE IF NOT EXISTS reviews (review_id TEXT PRIMARY KEY, transaction_id TEXT NOT NULL, dataset_id TEXT NOT NULL, state TEXT NOT NULL, note TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS review_events (event_id INTEGER PRIMARY KEY AUTOINCREMENT, review_id TEXT NOT NULL, state TEXT NOT NULL, note TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL)"
    )
    conn.commit()
    return conn


def create_review(review_id, transaction_id, dataset_id, state, note):
    now = datetime.now(timezone.utc).isoformat()
    conn = connect()
    conn.execute(
        "INSERT INTO reviews VALUES (?,?,?,?,?,?)",
        (review_id, transaction_id, dataset_id, state, note, now),
    )
    conn.execute(
        "INSERT INTO review_events(review_id,state,note,created_at) VALUES (?,?,?,?)",
        (review_id, state, note, now),
    )
    conn.commit()
    conn.close()


def update_review(review_id, state, note):
    now = datetime.now(timezone.utc).isoformat()
    conn = connect()
    cur = conn.execute(
        "UPDATE reviews SET state=?,note=? WHERE review_id=?", (state, note, review_id)
    )
    conn.execute(
        "INSERT INTO review_events(review_id,state,note,created_at) VALUES (?,?,?,?)",
        (review_id, state, note, now),
    )
    conn.commit()
    count = cur.rowcount
    conn.close()
    return count


def list_reviews(limit):
    conn = connect()
    rows = [
        dict(x)
        for x in conn.execute("SELECT * FROM reviews ORDER BY created_at DESC LIMIT ?", (limit,))
    ]
    conn.close()
    return rows
