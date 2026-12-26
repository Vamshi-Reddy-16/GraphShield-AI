# GraphShield-AI v4 release verification

## Verified for v4.0.0

- 33 backend tests passed; 3 optional service tests skipped locally.
- Ruff and `git diff --check` passed.
- Frontend unit test passed and Vite production build passed.
- Retrieval evaluation executed over the protected 50-question evaluation partition.
- Unsupported-query abstention regression passed.
- Delayed-label replay executed over 40 synthetic events with 16 evaluable outcomes,
  including 12 negatives and 4 positives.
- Exact release commit hosted workflows passed: standard verification, graph smoke,
  browser E2E, Docker runtime, XAI smoke and v3 research smoke.

## Evidence

- Retrieval report: `reports/graphrag_evaluation.json`
- Delayed-label report: `reports/v4_continuous_evaluation.json`
- Research PDF: `reports/graphshield_v3_research.pdf`
- Protocol: `docs/v4/evaluation-protocol.md`
- Evidence registry: `docs/v4/evidence-registry.json`

## Explicit limitations

Neural transformer embedding weights were not acquired because Hugging Face DNS
was unavailable; the active semantic provider is LSA and is disclosed by the API.
Grafana service execution, OpenTelemetry, live Kubernetes execution and Terraform
validation were not performed in this environment. These are not represented as
deployed or verified capabilities.
