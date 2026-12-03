"""Motion check: still objects never count, walking people do."""

from src.core.line_counter import LineCrossingCounter
from src.core.motion import MotionFilter
from src.core.types import Track


def tr(tid, x, y):
    return Track(tid, float(x), float(y), (0, 0, 1, 1))


def test_still_object_never_moving():
    m = MotionFilter(min_move_px=30)
    for f in range(1, 50):
        jitter = 5 if f % 2 else -5  # box centre wobbles a few px, like a real still detection
        assert m.update([tr(1, 100 + jitter, 100)], f) == set()


def test_walker_becomes_moving_and_stays_moving():
    m = MotionFilter(min_move_px=30)
    assert m.update([tr(1, 100, 100)], 1) == set()
    assert m.update([tr(1, 100, 120)], 2) == set()  # 20 px: not yet
    assert m.update([tr(1, 100, 130)], 3) == {1}  # 30 px: moving
    assert m.update([tr(1, 100, 100)], 4) == {1}  # stops / comes back: still counted as moving


def test_zero_turns_check_off():
    m = MotionFilter(min_move_px=0)
    assert m.update([tr(1, 100, 100)], 1) == {1}


def test_old_tracks_forgotten():
    m = MotionFilter(min_move_px=30, forget_after_frames=50)
    m.update([tr(1, 0, 0)], 1)
    m.update([tr(1, 0, 40)], 2)
    m.update([], 100)  # cleanup runs on frame 100
    assert 1 not in m.first_pos and 1 not in m.moving


def test_line_ignores_still_track_flipping_sides():
    """A still box that flickers across the line (e.g. half-detected) must not count."""
    c = LineCrossingCounter((0, 100), (200, 100), (100, 190), min_distance_px=8)
    for f, y in enumerate([60, 140, 60, 140], start=1):
        c.update([tr(1, 100, y)], f, moving_ids=set())
    assert (c.count_in, c.count_out) == (0, 0)


def test_person_who_starts_moving_near_line_is_counted():
    """Side is remembered while still, so the first move across the line counts."""
    c = LineCrossingCounter((0, 100), (200, 100), (100, 190), min_distance_px=8)
    m = MotionFilter(min_move_px=30)
    for f, y in enumerate([85, 85, 85, 130], start=1):  # waits above the line, then walks in
        t = [tr(1, 100, y)]
        c.update(t, f, moving_ids=m.update(t, f))
    assert c.count_in == 1
