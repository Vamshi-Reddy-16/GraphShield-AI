# Capability evidence matrix

| Capability | Implemented | Locally verified | CI | Notes |
|---|---:|---:|---:|---|
| Synthetic fixture and temporal checks | yes | yes | yes | 600 events; unknown labels preserved |
| Authorized AMLSim acquisition | yes | yes | graph job | 20K-cycle200 sample; raw data ignored |
| Classical AMLSim benchmark | yes | yes | graph job | graph/topology/combined representations |
| GCN/SAGE/GAT/GATv2/GIN/MLP | yes | yes | graph job | CPU execution; MPS host OS failure recorded |
| Calibration/anomaly/permutation evidence | yes | yes | no | JSON artifacts under reports/ |
| MLflow local tracking | yes | yes | no | run retrieved by client; local file store |
| DVC pipeline | yes | yes | no | `dvc repro/status/dag` passed locally |
| API review persistence | yes | yes | yes | SQLite immutable event rows |
| React workstation | yes | build/test | no | Browser host unavailable in this environment |
| Playwright/screenshots | no | no | no | Not claimed; browser access host unavailable |
| Redis independent worker | yes | yes | service workflow | At-least-once semantics |
| Kafka-compatible events | yes | optional service workflow | service workflow | Redpanda smoke; no exactly-once claim |
| PostgreSQL core repositories | yes | optional service workflow | service workflow | SQLAlchemy Core store; SQLite remains default |

