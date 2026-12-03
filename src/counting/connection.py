import redis

from src.config import RedisConfig


def connect(cfg: RedisConfig) -> redis.Redis:
    """Redis client with timeouts, so a dead Redis fails fast instead of hanging."""
    return redis.Redis.from_url(
        cfg.url,
        socket_connect_timeout=5,
        socket_timeout=10,  # must be longer than the consumer's block time
        health_check_interval=30,
        retry_on_timeout=True,
    )
