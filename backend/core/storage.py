import json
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
    conn.execute(
        "CREATE TABLE IF NOT EXISTS cases (case_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, title TEXT NOT NULL, node_id TEXT NOT NULL, dataset_id TEXT NOT NULL, status TEXT NOT NULL, priority TEXT NOT NULL, tags TEXT NOT NULL, evidence TEXT NOT NULL, assigned_to TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS case_events (event_id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT NOT NULL, event_type TEXT NOT NULL, actor TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL)"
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


CASE_STATES = {"OPEN", "UNDER_REVIEW", "NEEDS_EVIDENCE", "RESOLVED", "DISMISSED"}


def create_case(case_id, project_id, title, node_id, dataset_id, status, priority, tags, evidence, assigned_to=None):
    if status not in CASE_STATES:
        raise ValueError("invalid case state")
    now = datetime.now(timezone.utc).isoformat()
    conn = connect()
    conn.execute(
        "INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (case_id, project_id, title, node_id, dataset_id, status, priority, json.dumps(tags), json.dumps(evidence), assigned_to, now, now),
    )
    conn.execute(
        "INSERT INTO case_events(case_id,event_type,actor,payload,created_at) VALUES (?,?,?,?,?)",
        (case_id, "created", assigned_to or "local_demo", json.dumps({"status": status}), now),
    )
    conn.commit()
    conn.close()


def list_cases(project_id, limit=50, offset=0):
    conn = connect()
    rows = [dict(row) for row in conn.execute("SELECT * FROM cases WHERE project_id=? ORDER BY updated_at DESC LIMIT ? OFFSET ?", (project_id, limit, offset))]
    conn.close()
    for row in rows:
        row["tags"] = json.loads(row["tags"])
        row["evidence"] = json.loads(row["evidence"])
    return rows


def get_case(case_id, project_id):
    conn = connect()
    row = conn.execute("SELECT * FROM cases WHERE case_id=? AND project_id=?", (case_id, project_id)).fetchone()
    conn.close()
    if row is None:
        return None
    result = dict(row)
    result["tags"] = json.loads(result["tags"])
    result["evidence"] = json.loads(result["evidence"])
    return result


def update_case(case_id, project_id, status, note, actor):
    if status not in CASE_STATES:
        raise ValueError("invalid case state")
    now = datetime.now(timezone.utc).isoformat()
    conn = connect()
    cur = conn.execute("UPDATE cases SET status=?,updated_at=? WHERE case_id=? AND project_id=?", (status, now, case_id, project_id))
    if cur.rowcount:
        conn.execute("INSERT INTO case_events(case_id,event_type,actor,payload,created_at) VALUES (?,?,?,?,?)", (case_id, "status_changed", actor, json.dumps({"status": status, "note": note}), now))
    conn.commit()
    conn.close()
    return cur.rowcount


def case_events(case_id, project_id):
    conn = connect()
    exists = conn.execute("SELECT 1 FROM cases WHERE case_id=? AND project_id=?", (case_id, project_id)).fetchone()
    rows = [dict(row) for row in conn.execute("SELECT * FROM case_events WHERE case_id=? ORDER BY event_id", (case_id,))] if exists else []
    conn.close()
    for row in rows:
        row["payload"] = json.loads(row["payload"])
    return rows
