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
| LSA vector retrieval | yes | yes | standard CI | transformer weights unavailable |
| 100-question retrieval evaluation | yes | yes | v3 research smoke | retrieval is not answer correctness |
| Continuous synthetic replay | yes | yes | standard CI | no operational label-timing claim |
| PDF research export | yes | yes | standard CI | synthetic/permitted evidence only |
| Prometheus exposition | yes | yes | standard CI | service scrape not hosted-verified |
| Grafana dashboards | configuration | manifest only | no | service execution not claimed |
| Kubernetes topology | configuration | YAML parsed | no | cluster execution unavailable |
| Terraform architecture | configuration | files present | no | terraform binary unavailable |
| Heterogeneous GNN research | yes | bounded | pending v3 CI | synthetic fixture only |
| Link prediction research | yes | bounded | pending v3 CI | research-only |
| Kubernetes/Terraform | architecture only | manifest validation pending | no | not deployed |
