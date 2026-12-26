"""Optional SQLAlchemy Core store used when DATABASE_URL targets PostgreSQL."""
from __future__ import annotations

import json
import os
import secrets
from datetime import datetime, timezone


def enabled():
    return os.getenv("DATABASE_URL", "").startswith(("postgresql://", "postgresql+psycopg://"))


def _db():
    from sqlalchemy import Column, Integer, MetaData, String, Table, Text, create_engine
    metadata = MetaData()
    defs = {
        "users": [Column("user_id", String(128), primary_key=True), Column("email", String(256), unique=True), Column("password_hash", Text), Column("role", String(32)), Column("created_at", String(64))],
        "sessions": [Column("session_hash", String(128), primary_key=True), Column("user_id", String(128)), Column("csrf_hash", String(128)), Column("expires_at", String(64)), Column("revoked", Integer, default=0)],
        "reviews": [Column("review_id", String(128), primary_key=True), Column("transaction_id", String(128)), Column("dataset_id", String(128)), Column("state", String(32)), Column("note", Text), Column("created_at", String(64))],
        "review_events": [Column("event_id", Integer, primary_key=True), Column("review_id", String(128)), Column("state", String(32)), Column("note", Text), Column("created_at", String(64))],
        "cases": [Column("case_id", String(128), primary_key=True), Column("project_id", String(128)), Column("title", String(256)), Column("node_id", String(128)), Column("dataset_id", String(128)), Column("status", String(32)), Column("priority", String(32)), Column("tags", Text), Column("evidence", Text), Column("assigned_to", String(256)), Column("created_at", String(64)), Column("updated_at", String(64))],
        "case_events": [Column("event_id", Integer, primary_key=True), Column("case_id", String(128)), Column("event_type", String(64)), Column("actor", String(256)), Column("payload", Text), Column("created_at", String(64))],
        "model_records": [Column("model_id", String(128), primary_key=True), Column("version", String(64)), Column("architecture", String(64)), Column("state", String(32)), Column("dataset_id", String(128)), Column("artifact_sha256", String(64)), Column("feature_schema", Text), Column("validation_evidence", Text), Column("mlflow_run_id", String(128)), Column("created_at", String(64)), Column("updated_at", String(64))],
        "model_events": [Column("event_id", Integer, primary_key=True), Column("model_id", String(128)), Column("event_type", String(64)), Column("actor", String(256)), Column("payload", Text), Column("created_at", String(64))],
        "jobs": [Column("job_id", String(128), primary_key=True), Column("task", String(128)), Column("status", String(32)), Column("payload", Text), Column("result", Text), Column("error", Text), Column("idempotency_key", String(256)), Column("created_at", String(64))],
        "projects": [Column("project_id", String(128), primary_key=True), Column("owner_id", String(128)), Column("created_at", String(64))],
    }
    tables = {name: Table(name, metadata, *columns) for name, columns in defs.items()}
    engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
    metadata.create_all(engine)
    return engine, tables


def _now():
    return datetime.now(timezone.utc).isoformat()


def auth_register(email, password_hash, role):
    from sqlalchemy.exc import IntegrityError
    engine, t = _db()
    user_id = secrets.token_hex(16)
    try:
        with engine.begin() as c:
            c.execute(t["users"].insert().values(user_id=user_id, email=email.lower(), password_hash=password_hash, role=role, created_at=_now()))
    except IntegrityError as exc:
        raise ValueError("email is already registered") from exc
    return {"user_id": user_id, "email": email.lower(), "role": role}


def auth_user(email):
    from sqlalchemy import select
    engine, t = _db()
    with engine.connect() as c:
        row = c.execute(select(t["users"]).where(t["users"].c.email == email.lower())).mappings().first()
    return dict(row) if row else None


def auth_session_insert(session_hash, user_id, csrf_hash, expires_at):
    engine, t = _db()
    with engine.begin() as c:
        c.execute(t["sessions"].insert().values(session_hash=session_hash, user_id=user_id, csrf_hash=csrf_hash, expires_at=expires_at, revoked=0))


def auth_session_get(session_hash):
    from sqlalchemy import select
    engine, t = _db()
    with engine.connect() as c:
        stmt = select(t["sessions"], t["users"].c.email, t["users"].c.role).join(t["users"], t["users"].c.user_id == t["sessions"].c.user_id).where(t["sessions"].c.session_hash == session_hash, t["sessions"].c.revoked == 0)
        row = c.execute(stmt).mappings().first()
    return dict(row) if row else None


def auth_revoke(session_hash):
    engine, t = _db()
    with engine.begin() as c:
        c.execute(t["sessions"].update().where(t["sessions"].c.session_hash == session_hash).values(revoked=1))


def _json(value):
    return json.dumps(value)


def create_review(review_id, transaction_id, dataset_id, state, note):
    engine, t = _db()
    timestamp = _now()
    with engine.begin() as c:
        c.execute(t["reviews"].insert().values(review_id=review_id, transaction_id=transaction_id, dataset_id=dataset_id, state=state, note=note, created_at=timestamp))
        c.execute(t["review_events"].insert().values(review_id=review_id, state=state, note=note, created_at=timestamp))


def update_review(review_id, state, note):
    engine, t = _db()
    timestamp = _now()
    with engine.begin() as c:
        result = c.execute(t["reviews"].update().where(t["reviews"].c.review_id == review_id).values(state=state, note=note))
        c.execute(t["review_events"].insert().values(review_id=review_id, state=state, note=note, created_at=timestamp))
    return result.rowcount


def list_reviews(limit):
    from sqlalchemy import select
    engine, t = _db()
    with engine.connect() as c:
        rows = c.execute(select(t["reviews"]).order_by(t["reviews"].c.created_at.desc()).limit(limit)).mappings().all()
    return [dict(row) for row in rows]


def create_case(case_id, project_id, title, node_id, dataset_id, status, priority, tags, evidence, assigned_to=None):
    engine, t = _db()
    timestamp = _now()
    with engine.begin() as c:
        c.execute(t["cases"].insert().values(case_id=case_id, project_id=project_id, title=title, node_id=node_id, dataset_id=dataset_id, status=status, priority=priority, tags=_json(tags), evidence=_json(evidence), assigned_to=assigned_to, created_at=timestamp, updated_at=timestamp))
        c.execute(t["case_events"].insert().values(case_id=case_id, event_type="created", actor=assigned_to or "local_demo", payload=_json({"status": status}), created_at=timestamp))


def _decode_case(row):
    result = dict(row)
    result["tags"], result["evidence"] = json.loads(result["tags"]), json.loads(result["evidence"])
    return result


def list_cases(project_id, limit=50, offset=0):
    from sqlalchemy import select
    engine, t = _db()
    with engine.connect() as c:
        rows = c.execute(select(t["cases"]).where(t["cases"].c.project_id == project_id).order_by(t["cases"].c.updated_at.desc()).limit(limit).offset(offset)).mappings().all()
    return [_decode_case(row) for row in rows]


def get_case(case_id, project_id):
    from sqlalchemy import select
    engine, t = _db()
    with engine.connect() as c:
        row = c.execute(select(t["cases"]).where(t["cases"].c.case_id == case_id, t["cases"].c.project_id == project_id)).mappings().first()
    return _decode_case(row) if row else None


def update_case(case_id, project_id, status, note, actor):
    engine, t = _db()
    timestamp = _now()
    with engine.begin() as c:
        result = c.execute(t["cases"].update().where(t["cases"].c.case_id == case_id, t["cases"].c.project_id == project_id).values(status=status, updated_at=timestamp))
        if result.rowcount:
            c.execute(t["case_events"].insert().values(case_id=case_id, event_type="status_changed", actor=actor, payload=_json({"status": status, "note": note}), created_at=timestamp))
    return result.rowcount


def case_events(case_id, project_id):
    from sqlalchemy import select
    engine, t = _db()
    with engine.connect() as c:
        exists = c.execute(select(t["cases"].c.case_id).where(t["cases"].c.case_id == case_id, t["cases"].c.project_id == project_id)).first()
        rows = c.execute(select(t["case_events"]).where(t["case_events"].c.case_id == case_id).order_by(t["case_events"].c.event_id)).mappings().all() if exists else []
    result = [dict(row) for row in rows]
    for row in result:
        row["payload"] = json.loads(row["payload"])
    return result


def register_model(model_id, version, architecture, dataset_id, artifact_sha256, feature_schema, validation_evidence, mlflow_run_id=None, actor="local_demo"):
    engine, t = _db()
    timestamp = _now()
    with engine.begin() as c:
        c.execute(t["model_records"].delete().where(t["model_records"].c.model_id == model_id))
        c.execute(t["model_records"].insert().values(model_id=model_id, version=version, architecture=architecture, state="EXPERIMENTAL", dataset_id=dataset_id, artifact_sha256=artifact_sha256, feature_schema=_json(feature_schema), validation_evidence=_json(validation_evidence), mlflow_run_id=mlflow_run_id, created_at=timestamp, updated_at=timestamp))
        c.execute(t["model_events"].insert().values(model_id=model_id, event_type="registered", actor=actor, payload=_json({"state": "EXPERIMENTAL"}), created_at=timestamp))


def list_model_records():
    from sqlalchemy import select
    engine, t = _db()
    with engine.connect() as c:
        rows = c.execute(select(t["model_records"]).order_by(t["model_records"].c.updated_at.desc())).mappings().all()
    result = [dict(row) for row in rows]
    for row in result:
        row["feature_schema"], row["validation_evidence"] = json.loads(row["feature_schema"]), json.loads(row["validation_evidence"])
    return result


def transition_model(model_id, state, actor="local_demo"):
    engine, t = _db()
    timestamp = _now()
    with engine.begin() as c:
        if not c.execute(t["model_records"].select().where(t["model_records"].c.model_id == model_id)).first():
            return 0
        if state == "CHAMPION":
            c.execute(t["model_records"].update().where(t["model_records"].c.state == "CHAMPION").values(state="ARCHIVED", updated_at=timestamp))
        result = c.execute(t["model_records"].update().where(t["model_records"].c.model_id == model_id).values(state=state, updated_at=timestamp))
        c.execute(t["model_events"].insert().values(model_id=model_id, event_type="state_changed", actor=actor, payload=_json({"state": state}), created_at=timestamp))
    return result.rowcount


def model_events(model_id):
    from sqlalchemy import select
    engine, t = _db()
    with engine.connect() as c:
        rows = c.execute(select(t["model_events"]).where(t["model_events"].c.model_id == model_id).order_by(t["model_events"].c.event_id)).mappings().all()
    result = [dict(row) for row in rows]
    for row in result:
        row["payload"] = json.loads(row["payload"])
    return result


def job_save(job_id, task, status, payload, result=None, error=None, idempotency_key=None, created_at=None):
    engine, t = _db()
    values = {"job_id": job_id, "task": task, "status": status, "payload": _json(payload), "result": _json(result) if result is not None else None, "error": error, "idempotency_key": idempotency_key, "created_at": created_at or _now()}
    with engine.begin() as c:
        c.execute(t["jobs"].insert().values(**values))


def job_update(job_id, status, result=None, error=None):
    engine, t = _db()
    with engine.begin() as c:
        c.execute(t["jobs"].update().where(t["jobs"].c.job_id == job_id).values(status=status, result=_json(result) if result is not None else None, error=error))


def job_get(job_id):
    from sqlalchemy import select
    engine, t = _db()
    with engine.connect() as c:
        row = c.execute(select(t["jobs"]).where(t["jobs"].c.job_id == job_id)).mappings().first()
    if not row:
        return None
    result = dict(row)
    result["payload"] = json.loads(result["payload"])
    result["result"] = json.loads(result["result"]) if result["result"] else None
    return result
