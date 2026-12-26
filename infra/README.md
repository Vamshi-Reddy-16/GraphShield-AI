# Local infrastructure

`docker-compose.yml` runs the backend and frontend on loopback. PostgreSQL,
Redis, and Kafka-compatible transport remain optional. Prometheus and Grafana
are available through the `observability` profile:

```bash
GRAFANA_ADMIN_USER=admin GRAFANA_ADMIN_PASSWORD='local-only-password' \
  docker compose --profile observability up --build
```

The profile binds ports 9090 and 3000 to loopback only and uses a one-day
Prometheus retention window. Credentials must be supplied through the shell or
an ignored environment file; never commit them. The image runs as non-root UID
10001. Never expose the demo service publicly without an authentication and
privacy review.

