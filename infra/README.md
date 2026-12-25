# Local infrastructure

`docker-compose.yml` runs only the backend on loopback. PostgreSQL, Redis, and
Kafka-compatible transport are intentionally optional and are not represented
as available until independently verified. The image runs as non-root UID
10001. Never expose the demo service publicly without an authentication and
privacy review.

