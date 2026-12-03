"""The counting service: reads events from the Redis Stream and updates the counts.

Never loses or double counts an event:
  - reads through a consumer group, and ACKs an event only AFTER it is counted
  - a crash before the ACK leaves the event pending; on restart it is read again
    and update_counts.lua drops it if it was already counted (same event_id)
  - events left pending by a dead consumer are claimed after ``claim_idle_ms``
  - broken events go to a dead-letter stream instead of blocking the queue
"""

import logging
import threading
from collections import Counter
from collections.abc import Callable

import redis

from src.counting.events import BadEvent, CountEvent
from src.counting.rules import Rules
from src.counting.store import ApplyResult, CountStore

log = logging.getLogger(__name__)

ResultHandler = Callable[[CountEvent, ApplyResult], None]


class Consumer:
    def __init__(
        self,
        client: redis.Redis,
        store: CountStore,
        rules: Rules,
        stream: str = "pc:events",
        group: str = "counter",
        name: str = "counter-1",
        block_ms: int = 2000,
        batch: int = 100,
        claim_idle_ms: int = 60_000,
        on_result: ResultHandler | None = None,
    ):
        self.r = client
        self.store = store
        self.rules = rules
        self.stream = stream
        self.dead_stream = f"{stream}:dead"
        self.group = group
        self.name = name
        self.block_ms = block_ms
        self.batch = batch
        self.claim_idle_ms = claim_idle_ms
        self.on_result = on_result
        self.stats: Counter[str] = Counter()

    def ensure_group(self) -> None:
        try:
            self.r.xgroup_create(self.stream, self.group, id="0", mkstream=True)
            log.info("created consumer group %s on %s", self.group, self.stream)
        except redis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    # ---------- one message ----------

    def handle(self, msg_id: bytes | str, fields: dict | None) -> str:
        """Process one stream entry and ACK it. Returns what happened."""
        outcome = self._process(msg_id, fields)
        self.r.xack(self.stream, self.group, msg_id)
        self.stats[outcome] += 1
        return outcome

    def _process(self, msg_id: bytes | str, fields: dict | None) -> str:
        if not fields:  # entry was trimmed from the stream while pending
            return "missing"
        try:
            event = CountEvent.from_fields(fields)
        except BadEvent as exc:
            log.warning("bad event %s: %s -> %s", _s(msg_id), exc, self.dead_stream)
            self.r.xadd(self.dead_stream, {**fields, "error": str(exc)}, maxlen=10_000,
                        approximate=True)
            return "bad"

        decision = self.rules.decide(event)
        if not decision.accept:
            log.warning("rejected %s: %s", event.event_id, decision.reason)
            return "rejected"

        result = self.store.apply(event, affects_total=decision.affects_total)
        if self.on_result:
            try:
                self.on_result(event, result)
            except Exception:
                log.exception("on_result handler failed")
        if not result.applied:
            log.info("duplicate %s ignored", event.event_id)
            return "duplicate"
        log.debug("counted %s %s inside=%d", event.event_id, event.direction, result.inside)
        return "counted"

    # ---------- reading ----------

    def run_once(self) -> int:
        """Handle one batch. Order: my own pending -> stale from others -> new."""
        entries = self._read("0")  # my pending (left over from a crash)
        if not entries:
            entries = self._claim_stale()
        if not entries:
            entries = self._read(">", block=True)
        for msg_id, fields in entries:
            self.handle(msg_id, fields)
        return len(entries)

    def _read(self, start: str, block: bool = False) -> list:
        resp = self.r.xreadgroup(self.group, self.name, {self.stream: start},
                                 count=self.batch, block=self.block_ms if block else None)
        if not resp:
            return []
        return resp[0][1]

    def _claim_stale(self) -> list:
        resp = self.r.xautoclaim(self.stream, self.group, self.name,
                                 min_idle_time=self.claim_idle_ms, start_id="0-0",
                                 count=self.batch)
        claimed = resp[1] if resp else []
        if claimed:
            log.info("claimed %d stale events from dead consumers", len(claimed))
        return claimed

    def run(self, stop: threading.Event) -> None:
        self.ensure_group()
        log.info("consumer %s reading %s (group %s)", self.name, self.stream, self.group)
        delay = 1.0
        while not stop.is_set():
            try:
                self.run_once()
                delay = 1.0
            except redis.ConnectionError as exc:
                log.error("redis connection lost (%s), retry in %.0fs", exc, delay)
                stop.wait(delay)
                delay = min(delay * 2, 30.0)
            except redis.ResponseError as exc:
                if "NOGROUP" in str(exc):  # stream/group deleted while running
                    self.ensure_group()
                else:
                    raise
        log.info("consumer stopped. %s", dict(self.stats))


def _s(v: object) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)
