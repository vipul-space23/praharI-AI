from src.core.line_counter import LineCrossingCounter
from src.core.types import Track


# Horizontal line at y=100. The IN side is below it (y > 100).
A, B, IN_POINT = (0.0, 100.0), (200.0, 100.0), (100.0, 200.0)


def make_counter(**kw) -> LineCrossingCounter:
    return LineCrossingCounter(A, B, IN_POINT, min_distance_px=8, cooldown_frames=10, **kw)


def walk(counter, track_id, ys, x=100.0, start_frame=1):
    """Feed one track moving through the given y positions, one per frame."""
    for i, y in enumerate(ys):
        t = Track(track_id, x, y, (0, 0, 0, 0))
        counter.update([t], start_frame + i)


def test_walk_in():
    c = make_counter()
    walk(c, 1, [40, 70, 95, 105, 130, 160])
    assert (c.count_in, c.count_out) == (1, 0)


def test_walk_out():
    c = make_counter()
    walk(c, 1, [160, 130, 105, 95, 70, 40])
    assert (c.count_in, c.count_out) == (0, 1)


def test_jitter_near_line_not_counted():
    c = make_counter()
    walk(c, 1, [60, 98, 102, 99, 101, 97, 60])
    assert (c.count_in, c.count_out) == (0, 0)


def test_u_turn_not_counted():
    c = make_counter()
    walk(c, 1, [40, 70, 90, 70, 40])
    assert (c.count_in, c.count_out) == (0, 0)


def test_walking_around_the_end_not_counted():
    c = make_counter()
    walk(c, 1, [40, 70, 130, 160], x=300.0)  # x=300 is beyond the line end
    assert (c.count_in, c.count_out) == (0, 0)


def test_fast_person_jumping_over_line_is_counted():
    c = make_counter()
    walk(c, 1, [50, 150])  # skips the band in one frame
    assert c.count_in == 1


def test_two_people_counted_separately():
    c = make_counter()
    walk(c, 1, [40, 70, 130, 160])
    walk(c, 2, [160, 130, 70, 40], start_frame=50)
    assert (c.count_in, c.count_out) == (1, 1)


def test_entry_only_ignores_out():
    c = make_counter(role="entry_only")
    walk(c, 1, [160, 130, 70, 40])
    assert (c.count_in, c.count_out) == (0, 0)


def test_inside_never_below_zero():
    c = make_counter()
    walk(c, 1, [160, 130, 70, 40])
    assert c.inside == 0

def test_event_carries_camera_line_and_time():
    c = LineCrossingCounter(A, B, IN_POINT, min_distance_px=8, line_id="E2", camera_id="gate")
    events = []
    for i, y in enumerate([40, 160]):
        events += c.update([Track(7, 100.0, y, (0, 0, 0, 0))], i + 1, timestamp=123.0)
    assert len(events) == 1
    e = events[0]
    assert (e.camera_id, e.line_id, e.track_id, e.direction, e.timestamp) == (
        "gate", "E2", 7, "in", 123.0)


def test_old_track_state_is_forgotten():
    c = LineCrossingCounter(A, B, IN_POINT, min_distance_px=8, forget_after_frames=50)
    c.update([Track(1, 100.0, 40.0, (0, 0, 0, 0))], 1)
    assert 1 in c.last_side
    c.update([], 100)  # pruning runs every 100 frames
    assert 1 not in c.last_side and 1 not in c.last_seen_frame


def test_recent_track_state_is_kept():
    c = LineCrossingCounter(A, B, IN_POINT, min_distance_px=8, forget_after_frames=500)
    c.update([Track(1, 100.0, 40.0, (0, 0, 0, 0))], 1)
    c.update([], 100)
    assert 1 in c.last_side


def test_box_that_only_pokes_past_line_is_not_counted():
    """Real case (demo.mp4, ID 5): a person+shelf box drifted 31 px -> 16 px past the line,
    then vanished. With min_distance_px=25 that is not a crossing."""
    c = LineCrossingCounter(A, B, IN_POINT, min_distance_px=25, cooldown_frames=10)
    walk(c, 5, [100 + d for d in (30, 28, 25, 20, 15, 11, 9, -9, -12, -16)])
    assert (c.count_in, c.count_out) == (0, 0)


def test_real_walk_through_still_counted_with_wider_band():
    c = LineCrossingCounter(A, B, IN_POINT, min_distance_px=25, cooldown_frames=10)
    walk(c, 1, [100 + d for d in (-49, -30, -10, -8, 10, 16, 25, 37, 66)])
    assert (c.count_in, c.count_out) == (1, 0)
