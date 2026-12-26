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


class KafkaEventTransport:
    """Optional Kafka-compatible transport with at-least-once consumption."""

    def __init__(self, bootstrap_servers: str, topic: str = "graphshield.transaction.observed", group_id: str = "graphshield-worker"):
        try:
            from kafka import KafkaConsumer, KafkaProducer
        except ImportError as exc:  # pragma: no cover - optional integration
            raise RuntimeError("Kafka transport unavailable; install the kafka optional extra") from exc
        self._producer = KafkaProducer(bootstrap_servers=bootstrap_servers, value_serializer=lambda value: value.model_dump_json().encode())
        self._consumer = KafkaConsumer(topic, bootstrap_servers=bootstrap_servers, group_id=group_id, auto_offset_reset="earliest", enable_auto_commit=False, value_deserializer=lambda value: TransactionObserved.model_validate_json(value.decode()))
        self.topic = topic
        self._seen: set[str] = set()

    def publish(self, event: TransactionObserved):
        future = self._producer.send(self.topic, event)
        metadata = future.get(timeout=10)
        self._producer.flush()
        return {"event_id": event.event_id, "status": "published", "transport": "kafka_compatible", "partition": metadata.partition, "offset": metadata.offset}

    def consume_one(self, processor):
        records = self._consumer.poll(timeout_ms=5000, max_records=1)
        for messages in records.values():
            for message in messages:
                event = message.value
                if event.event_id in self._seen:
                    self._consumer.commit()
                    return {"event_id": event.event_id, "status": "duplicate"}
                result = processor(event)
                self._seen.add(event.event_id)
                self._consumer.commit()
                return {"event_id": event.event_id, "status": "completed", "processing": result}
        return None
