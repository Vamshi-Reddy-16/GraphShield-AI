"""Local Argon2id authentication and server-side session primitives."""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError

from backend.core.config import DATA_DIR

AUTH_DB = DATA_DIR / "graphshield.sqlite3"
PASSWORDS = PasswordHasher()
ROLES = {"administrator", "researcher", "analyst", "viewer"}


def _connect():
    conn = sqlite3.connect(AUTH_DB)
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE IF NOT EXISTS users (user_id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, role TEXT NOT NULL, created_at TEXT NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS sessions (session_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, csrf_hash TEXT NOT NULL, expires_at TEXT NOT NULL, revoked INTEGER NOT NULL DEFAULT 0)")
    conn.commit()
    return conn


def _pg():
    from backend.core import postgres_store
    return postgres_store if postgres_store.enabled() else None


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def register(email: str, password: str, role: str = "viewer") -> dict:
    if role not in ROLES:
        raise ValueError("invalid role")
    if len(password) < 12:
        raise ValueError("password must contain at least 12 characters")
    if pg := _pg():
        return pg.auth_register(email, PASSWORDS.hash(password), role)
    user_id = secrets.token_hex(16)
    conn = _connect()
    try:
        conn.execute("INSERT INTO users VALUES (?,?,?,?,?)", (user_id, email.lower(), PASSWORDS.hash(password), role, datetime.now(timezone.utc).isoformat()))
        conn.commit()
    except sqlite3.IntegrityError as exc:
        raise ValueError("email is already registered") from exc
    finally:
        conn.close()
    return {"user_id": user_id, "email": email.lower(), "role": role}


def login(email: str, password: str) -> tuple[str, str, dict] | None:
    if pg := _pg():
        row = pg.auth_user(email)
        if row is None:
            return None
        try:
            PASSWORDS.verify(row["password_hash"], password)
        except (VerifyMismatchError, ValueError):
            return None
        token = secrets.token_urlsafe(32)
        csrf = secrets.token_urlsafe(24)
        expires = datetime.now(timezone.utc) + timedelta(hours=8)
        pg.auth_session_insert(_digest(token), row["user_id"], _digest(csrf), expires.isoformat())
        return token, csrf, {"user_id": row["user_id"], "email": row["email"], "role": row["role"]}
    conn = _connect()
    row = conn.execute("SELECT * FROM users WHERE email=?", (email.lower(),)).fetchone()
    if row is None:
        conn.close()
        return None
    try:
        PASSWORDS.verify(row["password_hash"], password)
    except (VerifyMismatchError, ValueError):
        conn.close()
        return None
    token = secrets.token_urlsafe(32)
    csrf = secrets.token_urlsafe(24)
    expires = datetime.now(timezone.utc) + timedelta(hours=8)
    conn.execute("INSERT INTO sessions VALUES (?,?,?,?,0)", (_digest(token), row["user_id"], _digest(csrf), expires.isoformat()))
    conn.commit()
    conn.close()
    return token, csrf, {"user_id": row["user_id"], "email": row["email"], "role": row["role"]}


def session(token: str | None) -> dict | None:
    if not token:
        return None
    if pg := _pg():
        row = pg.auth_session_get(_digest(token))
        if row is None or datetime.fromisoformat(row["expires_at"]) <= datetime.now(timezone.utc):
            return None
        return {"user_id": row["user_id"], "email": row["email"], "role": row["role"], "csrf_hash": row["csrf_hash"]}
    conn = _connect()
    row = conn.execute("SELECT s.*, u.email, u.role FROM sessions s JOIN users u ON u.user_id=s.user_id WHERE s.session_hash=? AND s.revoked=0", (_digest(token),)).fetchone()
    conn.close()
    if row is None or datetime.fromisoformat(row["expires_at"]) <= datetime.now(timezone.utc):
        return None
    return {"user_id": row["user_id"], "email": row["email"], "role": row["role"], "csrf_hash": row["csrf_hash"]}


def csrf_valid(actor: dict, csrf: str | None) -> bool:
    return bool(csrf and secrets.compare_digest(actor["csrf_hash"], _digest(csrf)))


def revoke(token: str | None) -> None:
    if not token:
        return
    if pg := _pg():
        pg.auth_revoke(_digest(token))
        return
    conn = _connect()
    conn.execute("UPDATE sessions SET revoked=1 WHERE session_hash=?", (_digest(token),))
    conn.commit()
    conn.close()
