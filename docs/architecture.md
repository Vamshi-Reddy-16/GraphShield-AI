# Architecture

The platform has five boundaries: ingestion, feature/graph computation,
modeling, investigation API, and user interface. Every predictive feature is
timestamped and generated from records at or before the prediction event.

The default fixture is deterministic and isolated from real-data adapters.
The API never silently substitutes an unavailable model; it returns a typed
availability state. SQLite is the local persistence boundary; a future
PostgreSQL migration must preserve the event schema.

