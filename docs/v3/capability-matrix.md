# GraphShield-AI v3 capability matrix

| Capability | Implemented | Local verification | Hosted verification | Boundary |
|---|---:|---:|---:|---|
| Five synthetic serving GNNs | yes | yes | v2 workflows | synthetic artifacts only |
| GNNExplainer and SHAP | yes | yes | v2 XAI workflow | supported models only |
| Neo4j graph repository | yes | yes | v2 Neo4j workflow | optional service |
| Redis workers | yes | yes | v2 Redis workflow | at-least-once |
| PostgreSQL repositories | yes | yes | v2 PostgreSQL workflow | core repositories |
| Provenance knowledge graph | yes | yes | pending v3 CI | docs and synthetic facts |
| Deterministic graph RAG | yes | yes | pending v3 CI | no external LLM |
| Heterogeneous GNN research | yes | bounded | pending v3 CI | synthetic fixture only |
| Link prediction research | yes | bounded | pending v3 CI | research-only |
| Kubernetes/Terraform | architecture only | manifest validation pending | no | not deployed |
