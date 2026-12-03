"""Consumer against real Redis: crash safety, dedupe, bad events."""

import threading
import time

from src.config import AppConfig
from src.counting.consumer import Consumer
from src.counting.events import CountEvent
from src.counting.publisher import EventPublisher
from src.counting.rules import Rules
from src.counting.store import CountStore

STREAM, GROUP = "test:events", "counter"
LINE = {"id": "E1", "a": [0.1, 0.5], "b": [0.9, 0.5], "in_point": [0.5, 0.8]}
CFG = AppConfig(site={"id": "site1"}, cameras=[{"id": "cam1", "source": "x", "lines": [LINE]}])

_n = 0


def ev(direction="in", line="E1", event_id=None):
    global _n
    _n += 1
    return CountEvent(event_id or f"e{_n}", "site1", "cam1", line, direction, _n, time.time())


def setup(r, name="c1", claim_idle_ms=60_000):
    store = CountStore(r, "site1", "Asia/Kolkata")
    consumer = Consumer(r, store, Rules.from_config(CFG), STREAM, GROUP, name,
                        block_ms=100, claim_idle_ms=claim_idle_ms)
    consumer.ensure_group()
    return EventPublisher(r, STREAM), consumer, store


def drain(consumer):
    while consumer.run_once():
        pass


def pending(r):
    return r.xpending(STREAM, GROUP)["pending"]


def test_events_are_counted_and_acked(r):
    pub, consumer, store = setup(r)
    for d in ["in", "in", "out"]:
        pub.publish(ev(d))
    drain(consumer)
    c = store.get_counts()
    assert (c.total_in, c.total_out, c.inside) == (2, 1, 1)
    assert pending(r) == 0
    assert consumer.stats["counted"] == 3


def test_same_event_published_twice_counted_once(r):
    pub, consumer, store = setup(r)
    e = ev("in")
    pub.publish(e)
    pub.publish(e)  # publisher retry
    drain(consumer)
    assert store.get_counts().total_in == 1
    assert consumer.stats["duplicate"] == 1


def test_crash_before_ack_is_recovered_without_double_count(r):
    pub, consumer, store = setup(r)
    pub.publish(ev("in"))
    # Simulate: read + counted, then crash before XACK
    entries = consumer._read(">")
    consumer._process(*entries[0])
    assert pending(r) == 1
    # Restart: the pending event is read again, recognised as already counted, and ACKed
    _, restarted, _ = setup(r)
    drain(restarted)
    assert store.get_counts().total_in == 1
    assert pending(r) == 0
    assert restarted.stats["duplicate"] == 1


def test_dead_consumer_events_are_claimed(r):
    pub, dead, store = setup(r, name="dead")
    pub.publish(ev("in"))
    dead._read(">")  # took it, then died without processing
    _, alive, _ = setup(r, name="alive", claim_idle_ms=0)
    drain(alive)
    assert store.get_counts().total_in == 1
    assert pending(r) == 0


def test_bad_event_goes_to_dead_letter_and_does_not_block(r):
    pub, consumer, store = setup(r)
    r.xadd(STREAM, {"direction": "sideways"})
    pub.publish(ev("in"))
    drain(consumer)
    assert store.get_counts().total_in == 1
    assert r.xlen(f"{STREAM}:dead") == 1
    assert consumer.stats["bad"] == 1
    assert pending(r) == 0


def test_unknown_line_rejected(r):
    pub, consumer, store = setup(r)
    pub.publish(ev("in", line="NOPE"))
    drain(consumer)
    assert store.get_counts().total_in == 0
    assert consumer.stats["rejected"] == 1


def test_run_stops_on_event(r):
    pub, consumer, store = setup(r)
    stop = threading.Event()
    t = threading.Thread(target=consumer.run, args=(stop,))
    t.start()
    pub.publish(ev("in"))
    deadline = time.time() + 5
    while store.get_counts().total_in == 0 and time.time() < deadline:
        time.sleep(0.05)
    stop.set()
    t.join(timeout=5)
    assert not t.is_alive()
    assert store.get_counts().total_in == 1
