# GraphShield-AI v4.1.0 release verification

## Local verification

- Backend: 35 passed, 3 optional service tests skipped.
- Ruff and `git diff --check`: passed.
- Frontend test and production build: passed.
- SQLite backup/restore: integrity `ok`, zero foreign-key errors, checksum recorded.
- Prometheus/Grafana Compose configuration and all workflow YAML: parsed locally.
- OpenTelemetry endpoint: explicit disabled-by-default state without external services.

## Hosted verification added

- `observability-smoke` starts Prometheus and Grafana, verifies scrape targets,
  Prometheus queries, datasource connectivity and dashboard provisioning.
- `kubernetes-runtime` builds and deploys the synthetic application to disposable kind.
- `terraform-validate` runs formatting, backend-free initialization and validation.
- `security-supply-chain` uploads dependency audit outputs and Python/Node SBOMs.
- `optional-transformer-embedding-probe` attempts authorized public MiniLM acquisition
  without making standard CI depend on external model downloads.

## Remaining explicit limitation

The local and release environments could not acquire Hugging Face transformer weights
because DNS/network access was unavailable. LSA remains the active semantic provider;
the platform does not label it as transformer inference. No cloud resources are created.
