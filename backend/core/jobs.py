"""Bounded local job manager for replay and research-safe background work."""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone

from backend.core.replay import replay_events


@dataclass
class Job:
    job_id: str
    task: str
    status: str = "queued"
    result: dict | None = None
    error: str | None = None
    idempotency_key: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    future: Future | None = None

    def public(self) -> dict:
        return {
            "job_id": self.job_id,
            "task": self.task,
            "status": self.status,
            "result": self.result,
            "error": self.error,
            "idempotency_key": self.idempotency_key,
            "created_at": self.created_at,
            "executor": "local_in_process",
        }


class LocalJobManager:
    def __init__(self, max_workers: int = 2):
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="graphshield-job")
        self._jobs: dict[str, Job] = {}
        self._keys: dict[str, str] = {}
        self._lock = threading.Lock()

    def submit(self, task: str, *, start: int, limit: int, idempotency_key: str | None = None) -> Job:
        if task != "historical_replay":
            raise ValueError("unsupported job task")
        if idempotency_key and idempotency_key in self._keys:
            return self._jobs[self._keys[idempotency_key]]
        job = Job(str(uuid.uuid4()), task, idempotency_key=idempotency_key)
        with self._lock:
            self._jobs[job.job_id] = job
            if idempotency_key:
                self._keys[idempotency_key] = job.job_id
        self._persist(job, {"start": start, "limit": limit})
        job.future = self._executor.submit(self._run, job.job_id, start, limit)
        return job

    def _run(self, job_id: str, start: int, limit: int):
        with self._lock:
            job = self._jobs[job_id]
            job.status = "running"
        self._persist(job, {"start": start, "limit": limit})
        try:
            result = {"events": replay_events(start, limit), "start": start, "limit": limit, "simulated": True}
            with self._lock:
                job.status = "completed"
                job.result = result
            self._persist(job, {"start": start, "limit": limit}, result=result)
        except (RuntimeError, ValueError, OSError) as exc:
            with self._lock:
                job.status = "failed"
                job.error = f"job execution failed: {type(exc).__name__}"
            self._persist(job, {"start": start, "limit": limit}, error=job.error)

    @staticmethod
    def _persist(job, payload, result=None, error=None):
        try:
            from backend.core import postgres_store
            if postgres_store.enabled():
                if result is None and error is None and job.status == "queued":
                    postgres_store.job_save(job.job_id, job.task, job.status, payload, idempotency_key=job.idempotency_key, created_at=job.created_at)
                else:
                    postgres_store.job_update(job.job_id, job.status, result=result, error=error)
        except (ImportError, RuntimeError, OSError):
            pass

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status == "queued" and job.future and job.future.cancel():
                job.status = "cancelled"
            return job


manager = LocalJobManager()
