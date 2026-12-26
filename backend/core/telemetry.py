"""Optional OpenTelemetry setup with a safe no-op fallback.

Telemetry is deliberately optional so the offline application does not require
an external collector. Span attributes are limited to route and status metadata;
request bodies, identifiers and credentials are never recorded.
"""

from __future__ import annotations

import os


def instrument_app(app) -> dict:
    if os.getenv("GRAPHSHIELD_OTEL_ENABLED", "0") != "1":
        return {"available": False, "reason": "disabled_by_configuration"}
    try:
        from opentelemetry import trace
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, OTLPSpanExporter

        provider = TracerProvider(resource=Resource.create({"service.name": "graphshield-api"}))
        endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4318/v1/traces")
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        trace.set_tracer_provider(provider)
        FastAPIInstrumentor.instrument_app(app, excluded_urls="/health,/ready,/metrics")
        return {"available": True, "exporter": "otlp-http", "endpoint": endpoint}
    except (ImportError, RuntimeError, ValueError) as exc:
        return {"available": False, "reason": type(exc).__name__}
