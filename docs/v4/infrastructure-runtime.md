# v4.1 infrastructure runtime evidence

## Implemented locally

- Prometheus configuration with bounded one-day retention and an API scrape target.
- Grafana provisioning for the Prometheus datasource and GraphShield dashboard.
- Optional `observability` Compose profile bound to loopback ports 9090 and 3000.
- Guarded OpenTelemetry FastAPI instrumentation with OTLP/HTTP export and a safe
  disabled-by-default fallback.
- Non-destructive SQLite backup, checksum and restore-integrity verification.
- Terraform validation workflow and disposable kind Kubernetes workflow.
- Dependency audit and Python/Node SBOM workflow.

## Hosted verification workflow

The following workflows are intentionally separate from lightweight standard CI:

- `observability-smoke`: starts Prometheus and Grafana, generates synthetic API
  traffic, verifies the Prometheus target/query API, datasource and dashboard API.
- `terraform-validate`: runs `fmt`, backend-free `init` and `validate` without AWS
  credentials or resource creation.
- `kubernetes-runtime`: builds the two local images, loads them into a disposable
  kind cluster, waits for readiness and runs API inference smoke tests.
- `security-supply-chain`: runs dependency audits and uploads CycloneDX-style
  Python and Node SBOM artifacts. Audit findings are preserved rather than hidden.

These workflows are configuration/runtime evidence only until their individual
hosted runs complete. No AWS resources are provisioned and no external service is
required for the offline application.
