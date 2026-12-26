"""Create and round-trip the optional PostgreSQL application schema.

This validates the shared relational boundary without replacing the default
SQLite store.  It intentionally uses a disposable project/case fixture only.
"""

from __future__ import annotations

import os

from sqlalchemy import Column, Integer, MetaData, String, Table, Text, create_engine, insert, select


def main() -> None:
    url = os.environ["DATABASE_URL"]
    engine = create_engine(url, pool_pre_ping=True)
    metadata = MetaData()
    users = Table("users", metadata, Column("id", String(128), primary_key=True), Column("email", String(256), nullable=False, unique=True))
    projects = Table("projects", metadata, Column("id", String(128), primary_key=True), Column("owner_id", String(128), nullable=False))
    cases = Table("cases", metadata, Column("id", String(128), primary_key=True), Column("project_id", String(128), nullable=False), Column("status", String(32), nullable=False))
    case_events = Table("case_events", metadata, Column("id", Integer, primary_key=True), Column("case_id", String(128), nullable=False), Column("payload", Text, nullable=False))
    model_records = Table("model_records", metadata, Column("id", String(128), primary_key=True), Column("state", String(32), nullable=False), Column("artifact_sha256", String(64), nullable=False))
    metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(insert(users), {"id": "pg-smoke-user", "email": "pg-smoke@example.test"})
        connection.execute(insert(projects), {"id": "pg-smoke-project", "owner_id": "pg-smoke-user"})
        connection.execute(insert(cases), {"id": "pg-smoke-case", "project_id": "pg-smoke-project", "status": "OPEN"})
        connection.execute(insert(case_events), {"case_id": "pg-smoke-case", "payload": "created"})
        connection.execute(insert(model_records), {"id": "pg-smoke-model", "state": "CANDIDATE", "artifact_sha256": "0" * 64})
        assert connection.scalar(select(cases.c.id).where(cases.c.id == "pg-smoke-case")) == "pg-smoke-case"
        assert connection.scalar(select(case_events.c.case_id).where(case_events.c.case_id == "pg-smoke-case")) == "pg-smoke-case"
    print({"backend": "postgresql", "status": "passed", "tables": ["users", "projects", "cases", "case_events", "model_records"], "scope": "disposable_schema_round_trip"})


if __name__ == "__main__":
    main()
