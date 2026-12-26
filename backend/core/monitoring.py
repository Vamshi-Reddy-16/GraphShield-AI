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
        self._http_requests = Counter()
        self._http_latencies = deque(maxlen=500)

    def record_http(self, method: str, path: str, status: int, latency_ms: float):
        # Path labels are intentionally normalized to avoid identifiers and
        # unbounded cardinality in the optional Prometheus exposition.
        safe_path = path.split("?")[0]
        with self._lock:
            self._http_requests[(method, safe_path, str(status))] += 1
            self._http_latencies.append(latency_ms)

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
            return {"requests": dict(self._requests), "models": models, "http_requests": {"|".join(key): value for key, value in self._http_requests.items()}, "score_samples": scores[-100:], "privacy": "no raw transaction payloads retained"}

    def prometheus(self) -> str:
        with self._lock:
            lines = ["# HELP graphshield_http_requests_total HTTP requests handled", "# TYPE graphshield_http_requests_total counter"]
            for (method, path, status), count in self._http_requests.items():
                lines.append(f'graphshield_http_requests_total{{method="{method}",path="{path}",status="{status}"}} {count}')
            lines.extend(["# HELP graphshield_model_inference_ms Model inference duration in milliseconds", "# TYPE graphshield_model_inference_ms gauge"])
            for model_id, values in self._latencies.items():
                if values:
                    ordered = sorted(values)
                    lines.append(f'graphshield_model_inference_ms{{model="{model_id}",quantile="0.5"}} {ordered[len(ordered) // 2]}')
                    lines.append(f'graphshield_model_inference_ms{{model="{model_id}",quantile="0.95"}} {ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]}')
            return "\n".join(lines) + "\n"


monitor = Monitor()
