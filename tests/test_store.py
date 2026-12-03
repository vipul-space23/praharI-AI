"""CountStore + update_counts.lua against real Redis."""

from datetime import datetime
from zoneinfo import ZoneInfo

from src.counting.events import CountEvent
from src.counting.store import CountStore

TZ = "Asia/Kolkata"
NOON = datetime(2026, 11, 26, 12, 0, tzinfo=ZoneInfo(TZ)).timestamp()
DAY = "2026-11-26"

_n = 0


def ev(direction="in", line="E1", cam="cam1", ts=NOON, event_id=None):
    global _n
    _n += 1
    return CountEvent(event_id or f"e{_n}", "site1", cam, line, direction, _n, ts)


def make_store(r):
    return CountStore(r, "site1", TZ, keep_days=35)


def test_in_and_out_update_totals(r):
    s = make_store(r)
    s.apply(ev("in"))
    s.apply(ev("in"))
    res = s.apply(ev("out"))
    assert (res.applied, res.inside, res.total_in, res.total_out) == (True, 1, 2, 1)
    c = s.get_counts(DAY)
    assert (c.total_in, c.total_out, c.inside, c.peak) == (2, 1, 1, 2)
    assert c.lines == {"cam1:E1": {"in": 2, "out": 1}}


def test_duplicate_event_counted_once(r):
    s = make_store(r)
    e = ev("in")
    assert s.apply(e).applied is True
    again = s.apply(e)
    assert again.applied is False
    assert again.total_in == 1
    assert s.get_counts(DAY).lines["cam1:E1"]["in"] == 1


def test_inside_never_below_zero_and_underflow_recorded(r):
    s = make_store(r)
    s.apply(ev("out"))
    s.apply(ev("out"))
    c = s.get_counts(DAY)
    assert (c.inside, c.total_out, c.underflow) == (0, 2, 2)


def test_peak_keeps_highest_inside(r):
    s = make_store(r)
    for d in ["in", "in", "in", "out", "out", "in"]:
        s.apply(ev(d))
    c = s.get_counts(DAY)
    assert (c.inside, c.peak) == (2, 3)
    assert c.peak_ts == NOON


def test_line_not_counting_toward_total(r):
    s = make_store(r)
    s.apply(ev("in", line="INNER"), affects_total=False)
    c = s.get_counts(DAY)
    assert (c.total_in, c.inside) == (0, 0)
    assert c.lines["cam1:INNER"]["in"] == 1


def test_events_go_to_their_local_day(r):
    s = make_store(r)
    late = datetime(2026, 11, 26, 23, 59, tzinfo=ZoneInfo(TZ)).timestamp()
    early = datetime(2026, 11, 27, 0, 1, tzinfo=ZoneInfo(TZ)).timestamp()
    s.apply(ev("in", ts=late))
    s.apply(ev("in", ts=early))
    assert s.get_counts("2026-11-26").total_in == 1
    assert s.get_counts("2026-11-27").total_in == 1  # new day starts from 0


def test_keys_expire(r):
    s = make_store(r)
    s.apply(ev("in"))
    ttl = r.ttl(f"pc:site1:{DAY}:totals")
    assert 34 * 86400 < ttl <= 35 * 86400


def test_empty_day_reads_as_zero(r):
    c = make_store(r).get_counts("2020-01-01")
    assert (c.total_in, c.total_out, c.inside, c.peak, c.lines) == (0, 0, 0, 0, {})
