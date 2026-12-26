# Release verification

The project is a local-first research platform. Verification is divided into
standard CI, optional graph smoke CI, and local-only research runs.

## Standard offline path

```bash
make setup
make doctor
make data
make validate
make test
(cd frontend && npm ci && npm test -- --run && npm run build)
python -m ruff check backend graph ml sdk scripts tests
```

The standard workflow does not download AMLSim or Elliptic and does not load
restricted artifacts. It generates the deterministic synthetic fixture.

## Research path

```bash
make setup-graph
make audit-protocols
make train-gnn-advanced
make train-temporal-gnn
make train-elliptic  # requires local Elliptic files; outputs remain ignored
```

`make dvc-repro` verifies the lightweight deterministic DVC fixture pipeline.
`make mlops-smoke` verifies local MLflow persistence, but its report contains a
machine-specific artifact URI and is not automatically committed.

Browser and Docker are release gates only when their runtimes are actually
available. No screenshot or container result is claimed without execution.

## v2.0.0 hosted evidence

The final release candidate passed standard verification, browser E2E, Docker
runtime, graph smoke and PostgreSQL application tests on commit `3cb3d82`.
Kafka-compatible transport passed on `04f4a13`; SHAP passed on `6c7c34c`.
