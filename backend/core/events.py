"""Typed, bounded event processing for the synthetic replay transport.

The default transport is deliberately local and deterministic.  A broker adapter
can consume these same validated envelopes later; it is not implied here.
"""

from __future__ import annotations

from collections import Counter, deque
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Dict, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class TransactionObserved(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1, max_length=128)
    schema_version: str = Field(default="1.0", pattern=r"^1\.0$")
    project_id: str = Field(default="local-demo", min_length=1, max_length=128)
    dataset_id: str = Field(default="synthetic_ci_fixture", min_length=1, max_length=128)
    transaction_id: str = Field(min_length=1, max_length=128)
    node_id: Optional[str] = Field(default=None, max_length=128)
    event_timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    amount: Optional[float] = Field(default=None, ge=0, le=100000000)


class LocalEventTransport:
    def __init__(self, max_events: int = 500):
        self._lock = Lock()
        self._seen: set[str] = set()
        self._events = deque(maxlen=max_events)
        self._counts = Counter()

    def publish(self, event: TransactionObserved, processor=None) -> Dict[str, Any]:
        with self._lock:
            if event.event_id in self._seen:
                self._counts["duplicates"] += 1
                return {"event_id": event.event_id, "status": "duplicate", "transport": "offline_local"}
            self._seen.add(event.event_id)
            self._events.append(event.model_dump(mode="json"))
            self._counts["received"] += 1
        result: Dict[str, Any] = {"event_id": event.event_id, "status": "accepted", "transport": "offline_local"}
        if processor is not None:
            try:
                result["processing"] = processor(event)
                result["status"] = "completed"
                with self._lock:
                    self._counts["completed"] += 1
            except (RuntimeError, ValueError, OSError) as exc:
                result["status"] = "failed"
                result["error"] = type(exc).__name__
                with self._lock:
                    self._counts["failed"] += 1
        return result

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {"transport": "offline_local", "simulated": True, "counts": dict(self._counts), "recent_events": list(self._events)[-20:]}


events = LocalEventTransport()
