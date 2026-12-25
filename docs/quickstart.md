# Quickstart

## Offline demo

```bash
make setup
make doctor
make data
make demo
make dev
```

Open `http://127.0.0.1:8000/docs` and, in another terminal, run the frontend
with `cd frontend && npm ci && npm run dev -- --host 127.0.0.1`.

## Research mode

Install the bounded graph environment with `make setup-graph`. Research data is
opt-in. Use `make fetch-amlsim` for the authorized simulation sample and
`make fetch-elliptic` only when local research terms permit access. Elliptic
files are ignored and are never required by standard CI.

## API and SDK

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/model-registry
python sdk/example.py
```

Review mutations require `GRAPHSHIELD_API_TOKEN` and `X-API-Key` when the token
is configured. The default demo mode is loopback-only synthetic research data.
