# V3 observability

The API exposes a bounded Prometheus text endpoint at `/metrics`. Labels are
restricted to normalized route, method, status and model identifiers; raw
transaction identifiers, credentials and request bodies are excluded.

The checked-in `infra/prometheus.yml` is an optional scrape configuration. A
Prometheus server is not required for the offline application and is not
claimed as hosted-service verified by this repository.
