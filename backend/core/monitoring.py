"""Privacy-preserving in-process monitoring counters for local operation."""

from __future__ import annotations

from collections import Counter, deque
from threading import Lock
from time import time


class Monitor:
    def __init__(self):
        self._lock = Lock()
        self._requests = Counter()
        self._latencies: dict[str, deque[float]] = {}
        self._events = deque(maxlen=200)

    def record(self, model_id: str, latency_ms: float, status: str = "success", score: float | None = None):
        with self._lock:
            self._requests[f"{model_id}:{status}"] += 1
            self._latencies.setdefault(model_id, deque(maxlen=200)).append(latency_ms)
            self._events.append({"timestamp": time(), "model_id": model_id, "status": status, "score": score})

    def snapshot(self) -> dict:
        with self._lock:
            models = {}
            for model_id, values in self._latencies.items():
                ordered = sorted(values)
                models[model_id] = {
                    "count": len(values),
                    "p50_ms": ordered[len(ordered) // 2],
                    "p95_ms": ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))],
                    "status_counts": {key.split(":", 1)[1]: value for key, value in self._requests.items() if key.startswith(model_id + ":")},
                }
            scores = [event["score"] for event in self._events if event["score"] is not None]
            return {"requests": dict(self._requests), "models": models, "score_samples": scores[-100:], "privacy": "no raw transaction payloads retained"}


monitor = Monitor()
