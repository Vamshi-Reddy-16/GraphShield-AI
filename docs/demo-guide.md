# Five-minute demonstration

1. Run `make setup && make demo`.
2. Start the API with `make dev` and open `/docs`.
3. Call `/v1/datasets` to show the explicitly synthetic fixture and provenance.
4. Call `/v1/graph/acct-001?depth=1&limit=10` for bounded graph context.
5. Call `/v1/experiments/gnn` and `/v1/experiments/research-suite` to show
   actual measured research artifacts when available.
6. Submit a simulated review using `X-API-Key` and inspect `/v1/reviews`.

State clearly that detector scores and graph evidence are research indicators,
not confirmed financial crime findings.
