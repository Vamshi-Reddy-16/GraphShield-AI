import os

import pytest

from backend.core import redis_jobs

pytestmark = pytest.mark.skipif(not os.getenv("GRAPHSHIELD_REDIS_URL"), reason="Redis service not configured")


def test_redis_job_round_trip():
    job = redis_jobs.submit("historical_replay", 0, 2, "redis-test-1")
    assert job["executor"] == "redis_independent_worker"
    completed = redis_jobs.consume_once(timeout=2)
    assert completed["status"] == "completed"
    assert len(completed["result"]["events"]) == 2
    duplicate = redis_jobs.submit("historical_replay", 0, 2, "redis-test-1")
    assert duplicate["job_id"] == job["job_id"]
