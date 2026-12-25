# GraphShield-AI

GraphShield-AI is an open-source, locally runnable research platform for
explainable financial fraud detection and graph intelligence. It combines
chronologically safe transaction features, NetworkX graph analytics, classical
benchmarks, optional graph neural networks, anomaly detection, and a FastAPI
investigation API. It is a research and simulation system: it does not connect
to banks, execute transactions, or establish that a person committed a crime.

## Five-minute demo

```bash
python3 -m venv .venv && . .venv/bin/activate
make setup
make demo
make dev
```

Open `http://127.0.0.1:8000/docs`. The offline fixture is explicitly labelled
`synthetic_ci_fixture`; generated reports are written under `reports/`.

## Graph research benchmark

```bash
make setup-graph
make graph-health
make audit-amlsim
make train-gnn
make train-amlsim
make research-suite
```

The repository can acquire the public IBM AMLSim sample into ignored
`data/raw/` storage using the source recorded in
`datasets/manifests/amlsim_20k_cycle200.json`. It is a synthetic virtual-world
AML benchmark, not observed banking telemetry. On the verified Apple Silicon
runtime, CPU graph message passing and backpropagation passed; MPS was built
into the wheel but graph execution failed because the host macOS version does
not meet the runtime requirement, so training falls back to CPU.

The acquired sample contains 20,000 nodes, 117,805 transactions, and 945 fraud
labels. The transductive temporal-snapshot GNN experiment cuts graph edges at
transaction time 84 and uses disjoint stratified node masks. The report in
`reports/gnn_amlsim_suite.json` records measured architecture results and
training durations.

## Architecture

```mermaid
flowchart LR
  A[Data ingestion] --> B[Temporal feature engineering]
  B --> C[Transaction graph construction]
  C --> D[Classical and GNN detectors]
  D --> E[Explainability and calibration]
  E --> F[Review queue]
  F --> G[FastAPI]
  G --> H[Investigation dashboard]
```

See [docs/architecture.md](docs/architecture.md), [docs/data-audit.md](docs/data-audit.md),
and [research/protocol.md](research/protocol.md) for scope and methodology.

## Dataset policy

The default pipeline uses a deterministic, clearly labelled synthetic fixture
for offline development and CI. Public dataset candidates and their provenance
status are tracked in `docs/data-audit.md`; no dataset is redistributed until
its license permits it. Unknown labels remain unknown and are not relabelled as
legitimate. Real-data acquisition is opt-in and must populate `data/raw/`.

## API and SDK

```bash
curl http://127.0.0.1:8000/health
curl 'http://127.0.0.1:8000/v1/transactions/tx-0001'
```

The typed Python SDK example is in `sdk/example.py`.

## Limitations

The initial release is an offline research foundation. GNN, MLflow, DVC,
Kafka, Redis, and browser workflows are optional work packages and are only
reported as verified when their dependencies and services actually run.

