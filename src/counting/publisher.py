"""Send count events into the Redis Stream. Used by the simulator now, the video in task 7."""

import redis

from src.counting.events import CountEvent


class EventPublisher:
    def __init__(self, client: redis.Redis, stream: str = "pc:events", maxlen: int = 100_000):
        self.r = client
        self.stream = stream
        self.maxlen = maxlen

    def publish(self, event: CountEvent) -> str:
        """Append one event. Returns the stream entry id. Raises on Redis errors."""
        entry_id = self.r.xadd(self.stream, event.to_fields(), maxlen=self.maxlen,
                               approximate=True)
        return entry_id.decode() if isinstance(entry_id, bytes) else str(entry_id)
