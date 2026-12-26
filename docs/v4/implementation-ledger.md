# GraphShield-AI v4 implementation ledger

## Completed in this increment

- Added deterministic evidence sufficiency and citation validation to Graph RAG.
- Added an unsupported-query regression test and protected evaluation reporting.
- Added a delayed-label synthetic champion/challenger replay with event-time cutoff.
- Added a v4 evaluation API endpoint and persisted replay evidence.

## Verified locally

- Graph RAG supported-question contract passes.
- Unsupported-question contract abstains explicitly.
- Retrieval evaluation completed over 100 documented questions.
- Delayed-label replay completed over 40 events with both outcome classes.
- Five serving GNN artifacts remain available through the existing v3 serving suite.

## Environment-dependent or unavailable

- Transformer embedding weights were not acquired because Hugging Face DNS/network
  access was unavailable. LSA remains the explicitly reported semantic provider.
- Prometheus exposition exists; a live Prometheus service scrape was not run in
  this local environment.
- Grafana, OpenTelemetry, Kubernetes runtime, and Terraform execution remain
  configuration/validation work rather than deployed-service evidence.

## Scientific boundaries

The replay labels are an explicitly synthetic delayed-label protocol. They do not
establish operational fraud forecasting and do not alter the historical AMLSim or
Elliptic research results. Champion/challenger comparison is observational; model
promotion still requires the existing governance transition.
