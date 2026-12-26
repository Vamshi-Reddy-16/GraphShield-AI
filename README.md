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

The React workstation runs from `frontend/` with `npm ci && npm run dev`.
The API, SDK, replay, review workflow, model availability contract, and local
job lifecycle all operate against loopback-only research data.

## v2 graph serving and cases

The v2 extension adds a reproducibly trained synthetic GraphSAGE artifact and
graph-aware FastAPI inference:

```bash
make train-serving-gnn
make validate-serving-artifacts
make benchmark-inference
make serving-smoke
```

`POST /v1/inference` accepts `synthetic-graphsage-v1` with a `node_id`, and
`POST /v1/inference/batch` supports up to 100 bounded requests. Responses state
the graph context used, artifact checksum, latency, and limitations. Case
records are available under `/v1/cases`; `/v1/copilot/query` is a deterministic
local evidence assistant with no external provider or credential requirement.
See [docs/v2-architecture.md](docs/v2-architecture.md) and the
[v2 implementation ledger](docs/v2-implementation-ledger.md).

The v2 serving suite includes independently loaded synthetic GCN, GraphSAGE,
GATv2, PNA and TransformerConv artifacts with checksum validation. The
explanation API supports bounded GNNExplainer and optional SHAP explanations
for the trusted synthetic logistic artifact. PostgreSQL persistence and a
Kafka-compatible event transport are optional service modes; SQLite and the
deterministic local event transport remain the offline defaults.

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

Measured AMLSim results include PNA test PR-AUC `0.374` and TransformerConv
test PR-AUC `0.354` under that protocol. A separate snapshot GraphSAGE plus GRU
experiment achieved validation PR-AUC `0.268` and test PR-AUC `0.242`; it is
retrospective temporal representation learning, not future-fraud prediction.

The local Elliptic audit contains 203,769 nodes, 234,355 edges, 4,545 illicit,
42,019 licit, and 157,205 unknown labels. Its known-label Extra Trees
chronological benchmark reached PR-AUC `0.789` on the combined representation.
Elliptic raw and derived research artifacts remain local-only.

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

Useful routes include `/v1/datasets`, `/v1/model-registry`, bounded graph
exploration under `/v1/graph/{node_id}`, experiment reports, `/v1/reviews`, and
the bounded local job lifecycle under `/v1/jobs`. Unavailable model identifiers
return an explicit error; the API does not silently substitute a detector.

## Evidence and governance

The experiment registry is in [research/experiment_registry.json](research/experiment_registry.json).
See [docs/research-limitations.md](docs/research-limitations.md),
[docs/dataset-governance.md](docs/dataset-governance.md), and
[docs/release-verification.md](docs/release-verification.md) for evidence
boundaries, restricted-data policy, and verification commands.

## Limitations

This is a research platform, not a banking system. It does not connect to
financial accounts or execute transactions. Fraud scores are indicators for
simulated review, not proof of criminal behavior. Browser E2E, Docker runtime,
Redis/Kafka, and production-grade authentication are only reported as verified
when those runtimes actually execute.

