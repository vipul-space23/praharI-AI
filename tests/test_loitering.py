"""Vehicle loitering: warn once after N seconds, survive short hides and ID changes."""

import pytest

from src.core.types import Track
from src.zones.loitering import LoiterZone

SQUARE = [(0, 0), (100, 0), (100, 100), (0, 100)]


def car(tid, x=50, y=50, cls=2):
    return Track(tid, float(x), float(y), (0, 0, 1, 1), cls)


def run(zone, frames):
    """frames: list of (time, [tracks]). Returns all events."""
    events = []
    for ts, tracks in frames:
        events += zone.update(tracks, ts)
    return events


def test_needs_three_corners():
    with pytest.raises(ValueError):
        LoiterZone([(0, 0), (1, 1)])


def test_short_stop_no_warning():
    z = LoiterZone(SQUARE, loiter_seconds=10)
    assert run(z, [(t, [car(1)]) for t in range(0, 9)]) == []
    assert not z.alarm and z.vehicles_inside == 1


def test_warns_once_after_limit_then_end_when_it_leaves():
    z = LoiterZone(SQUARE, loiter_seconds=10, grace_seconds=3)
    frames = [(t, [car(1)]) for t in range(0, 16)]  # parked 15 s
    frames += [(t, []) for t in range(16, 21)]  # gone
    ev = run(z, frames)
    assert [(e.kind, e.track_id, e.cls) for e in ev] == [("start", 1, 2), ("end", 1, 2)]
    assert ev[0].seconds == 10 and ev[1].seconds == 15
    assert not z.alarm and z.vehicles_inside == 0


def test_alarm_while_over_limit():
    z = LoiterZone(SQUARE, zone_id="Z2", loiter_seconds=5)
    run(z, [(t, [car(1)]) for t in range(0, 7)])
    assert z.alarm and z.loitering == 1
    assert z.timers() == {1: 6}


def test_car_outside_zone_ignored():
    z = LoiterZone(SQUARE, loiter_seconds=2)
    assert run(z, [(t, [car(1, x=300)]) for t in range(0, 10)]) == []
    assert z.vehicles_inside == 0


def test_short_hide_does_not_reset_timer():
    """A bus drives in front of the parked car for 2 s: the stay continues."""
    z = LoiterZone(SQUARE, loiter_seconds=10, grace_seconds=3)
    frames = [(t, [car(1)]) for t in range(0, 6)]
    frames += [(t, []) for t in (6, 7)]  # hidden
    frames += [(t, [car(1)]) for t in range(8, 12)]
    ev = run(z, frames)
    assert [e.kind for e in ev] == ["start"]  # 0..10 s counted as one stay


def test_long_absence_resets_timer():
    z = LoiterZone(SQUARE, loiter_seconds=10, grace_seconds=3)
    frames = [(t, [car(1)]) for t in range(0, 6)]
    frames += [(t, []) for t in range(6, 11)]  # gone 5 s > grace
    frames += [(t, [car(1)]) for t in range(11, 18)]  # back, only 7 s
    assert run(z, frames) == []


def test_new_id_after_hide_takes_over_timer():
    """Tracker gives the parked car a new ID (1 -> 7) after it was hidden: no restart."""
    z = LoiterZone(SQUARE, loiter_seconds=10, grace_seconds=3)
    frames = [(t, [car(1)]) for t in range(0, 6)]
    frames += [(6, [])]
    frames += [(t, [car(7, x=55)]) for t in range(7, 12)]
    ev = run(z, frames)
    assert [(e.kind, e.track_id) for e in ev] == [("start", 7)]
    assert ev[0].seconds == 10


def test_two_cars_have_own_timers():
    z = LoiterZone(SQUARE, loiter_seconds=10)
    frames = [(t, [car(1, x=10)]) for t in range(0, 5)]
    frames += [(t, [car(1, x=10), car(2, x=90)]) for t in range(5, 12)]
    ev = run(z, frames)
    assert [(e.kind, e.track_id) for e in ev] == [("start", 1)]  # car 2 only 6 s
    assert z.timers() == {1: 11, 2: 6}


def test_new_car_next_to_visible_car_does_not_steal_its_timer():
    z = LoiterZone(SQUARE, loiter_seconds=10, handover_px=60)
    frames = [(t, [car(1, x=40)]) for t in range(0, 8)]
    frames += [(8, [car(1, x=40), car(2, x=60)])]  # car 2 arrives 20 px away, car 1 still seen
    run(z, frames)
    assert z.timers() == {1: 8, 2: 0}
