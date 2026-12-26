"""Optional Redis-backed job queue with explicit at-least-once semantics."""

from __future__ import annotations

import json
import os
import time
import uuid

QUEUE = "graphshield:jobs"


def _client():
    try:
        import redis
    except ImportError as exc:  # pragma: no cover - optional service
        raise RuntimeError("redis package unavailable; install the optional worker extra") from exc
    return redis.Redis.from_url(os.getenv("GRAPHSHIELD_REDIS_URL", "redis://127.0.0.1:6379/0"), decode_responses=True)


def submit(task: str, start: int, limit: int, idempotency_key: str | None = None) -> dict:
    client = _client()
    if idempotency_key:
        existing = client.get(f"graphshield:idempotency:{idempotency_key}")
        if existing:
            return json.loads(client.get(f"graphshield:job:{existing}"))
    job = {
        "job_id": str(uuid.uuid4()),
        "task": task,
        "status": "queued",
        "result": None,
        "error": None,
        "idempotency_key": idempotency_key,
        "created_at": time.time(),
        "executor": "redis_independent_worker",
    }
    pipe = client.pipeline()
    pipe.set(f"graphshield:job:{job['job_id']}", json.dumps(job), ex=3600)
    if idempotency_key:
        pipe.set(f"graphshield:idempotency:{idempotency_key}", job["job_id"], ex=3600)
    pipe.rpush(QUEUE, json.dumps({"job_id": job["job_id"], "task": task, "start": start, "limit": limit}))
    pipe.execute()
    return job


def get(job_id: str) -> dict | None:
    value = _client().get(f"graphshield:job:{job_id}")
    return json.loads(value) if value else None


def set_status(job_id: str, status: str, *, result=None, error=None):
    client = _client()
    job = get(job_id)
    if not job:
        return None
    job.update({"status": status, "result": result, "error": error})
    client.set(f"graphshield:job:{job_id}", json.dumps(job), ex=3600)
    return job


def consume_once(timeout: int = 5) -> dict | None:
    client = _client()
    item = client.blpop(QUEUE, timeout=timeout)
    if not item:
        return None
    payload = json.loads(item[1])
    set_status(payload["job_id"], "running")
    try:
        if payload["task"] != "historical_replay":
            raise ValueError("unsupported Redis job task")
        from backend.core.replay import replay_events

        result = {"events": replay_events(payload["start"], payload["limit"]), "start": payload["start"], "limit": payload["limit"], "simulated": True}
        return set_status(payload["job_id"], "completed", result=result)
    except (RuntimeError, ValueError, OSError) as exc:
        return set_status(payload["job_id"], "failed", error=f"job execution failed: {type(exc).__name__}")

