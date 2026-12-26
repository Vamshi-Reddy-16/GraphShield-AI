"""Round-trip one synthetic event through a Kafka-compatible broker."""
from __future__ import annotations

import os
import time

from backend.core.events import KafkaEventTransport, TransactionObserved


def main():
    transport = KafkaEventTransport(os.getenv("GRAPHSHIELD_KAFKA_BOOTSTRAP", "127.0.0.1:9092"), topic="graphshield-smoke", group_id=f"graphshield-smoke-{time.time_ns()}")
    event = TransactionObserved(event_id=f"kafka-smoke-{time.time_ns()}", transaction_id="tx-kafka-smoke", node_id="acct-001")
    published = transport.publish(event)
    processed = transport.consume_one(lambda item: {"transaction_id": item.transaction_id, "simulated": True})
    if not processed or processed["status"] != "completed":
        raise SystemExit("Kafka-compatible event was not consumed")
    duplicate_result = transport.consume_one(lambda item: {"transaction_id": item.transaction_id})
    print({"published": published, "processed": processed, "duplicate": duplicate_result, "delivery": "at_least_once_with_consumer_deduplication"})


if __name__ == "__main__":
    main()
