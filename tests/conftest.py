import pytest
import redis

TEST_REDIS_URL = "redis://127.0.0.1:6379/15"  # db 15 = tests only; real counts live in db 0


@pytest.fixture
def r():
    """A clean real Redis database. Skips the test if Redis is not running."""
    client = redis.Redis.from_url(TEST_REDIS_URL)
    try:
        client.ping()
    except redis.ConnectionError:
        pytest.skip("Redis not running: docker compose -f deploy/docker-compose.yml up -d")
    client.flushdb()
    yield client
    client.flushdb()
    client.close()
