"""Optional PostgreSQL capability probe and fixture parity utility.

SQLite remains the default application store.  This module intentionally does
not claim that every legacy repository has been migrated to PostgreSQL.
"""

from __future__ import annotations

from typing import Dict, Optional


def health(database_url: Optional[str] = None) -> Dict[str, object]:
    url = database_url or __import__("os").getenv("DATABASE_URL")
    if not url or not url.startswith(("postgresql://", "postgresql+psycopg://")):
        return {"available": False, "backend": "postgresql", "reason": "DATABASE_URL is not configured"}
    try:
        from sqlalchemy import create_engine, text
        from sqlalchemy.exc import SQLAlchemyError
    except ImportError:
        return {"available": False, "backend": "postgresql", "reason": "SQLAlchemy optional dependency is not installed"}
    try:
        engine = create_engine(url, pool_pre_ping=True)
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return {"available": True, "backend": "postgresql", "schema_version": "core-v1", "repository_scope": "core_application_repositories", "repositories": ["users", "sessions", "reviews", "cases", "case_events", "model_records", "model_events", "jobs"]}
    except SQLAlchemyError as exc:  # do not expose connection details
        return {"available": False, "backend": "postgresql", "reason": type(exc).__name__}
