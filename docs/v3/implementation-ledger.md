# v3 implementation ledger

| Package | Status | Evidence |
|---|---|---|
| v2 audit and architecture | implemented | `docs/v3/architecture.md` |
| Knowledge graph and provenance | implemented locally | `/v1/knowledge/health` |
| Deterministic graph RAG | implemented locally | `/v1/graphrag/query` |
| Heterogeneous GNN | executable research experiment | `make hetero-research` |
| Link prediction | executable research baseline | `make link-research` |
| Structural transformer and masked reconstruction | executable bounded experiment | `make transformer-research` |
| Semantic/vector retrieval | implemented locally | `make build-knowledge-index`, `/v1/retrieval/semantic` |
| 100-question Graph RAG evaluation | locally verified | `make evaluate-graphrag` |
| Continuous champion/challenger replay | locally verified | `make continuous-evaluation` |
| PDF report generation | locally verified | `make generate-research-pdf` |
| Prometheus/Grafana | metrics implemented; service config added | `/metrics`, `infra/grafana` |
| Kubernetes/Terraform | configuration only | `infra/k8s`, `infra/terraform` |
| Graph transformer extension | research-only, bounded | existing TransformerConv suite |
| External LLM provider | unavailable by default | no credentials or external calls |
| Kubernetes/AWS deployment | architecture only | no deployment claimed |

All v3 results must record dataset, protocol, seed, runtime and limitations.
No synthetic result is comparable to historical AMLSim or Elliptic results
unless the dataset and evaluation protocol are identical.
