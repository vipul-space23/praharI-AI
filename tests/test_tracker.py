"""ByteTrack: IDs stay stable for a person walking, also when half-hidden."""

from src.config import TrackerConfig
from src.core.types import Detection
from src.vision.tracker import ByteTrackTracker, make_tracker


def walking_person(frames=30, x0=100.0, step=4.0):
    for i in range(frames):
        x = x0 + i * step
        yield [Detection(x, 100.0, x + 40, 220.0, 0.9)]


def test_one_walking_person_keeps_one_id():
    tracker = ByteTrackTracker()
    ids = set()
    last = None
    for dets in walking_person():
        for t in tracker.update(dets):
            ids.add(t.track_id)
            last = t
    assert len(ids) == 1
    # count point = centre of the box (box y goes 100..220)
    assert last is not None and abs(last.y - 160.0) < 5


def test_bytetrack_two_people_two_ids():
    tr = ByteTrackTracker()
    ids = set()
    for i in range(20):
        dets = [Detection(100 + i * 3, 100, 140 + i * 3, 220, 0.9),
                Detection(400 - i * 3, 100, 440 - i * 3, 220, 0.9)]
        ids |= {t.track_id for t in tr.update(dets)}
    assert len(ids) == 2


def test_bytetrack_low_conf_box_keeps_track_alive():
    tr = ByteTrackTracker(track_high_thresh=0.4, track_low_thresh=0.1)
    ids = set()
    for i in range(20):
        conf = 0.2 if 8 <= i < 14 else 0.9  # person half-hidden for 6 frames
        out = tr.update([Detection(100 + i * 3, 100, 140 + i * 3, 220, conf)])
        ids |= {t.track_id for t in out}
        if 8 <= i < 14:
            assert out, "track should be kept alive by the low-confidence box"
    assert len(ids) == 1


def test_bytetrack_ids_are_per_camera():
    a, b = ByteTrackTracker(), ByteTrackTracker()
    for dets in walking_person(5):
        ta = a.update(dets)
        tb = b.update(dets)
    assert ta[0].track_id == tb[0].track_id == 1


def test_empty_frames_are_fine():
    assert ByteTrackTracker().update([]) == []


def test_factory_uses_config_settings():
    tr = make_tracker(TrackerConfig(track_buffer=60))
    assert isinstance(tr, ByteTrackTracker)
    assert tr.tracker.args.track_buffer == 60
    assert tr.count_point == "center"


def test_bottom_count_point_is_at_the_feet():
    tracker = make_tracker(TrackerConfig(), count_point="bottom")
    last = None
    for dets in walking_person():
        for t in tracker.update(dets):
            last = t
    # box y goes 100..220 -> feet at 220; x stays the middle of the box
    assert last is not None and abs(last.y - 220.0) < 5
    x1, _, x2, _ = last.box
    assert abs(last.x - (x1 + x2) / 2) < 1


def test_unknown_count_point_is_an_error():
    import pytest

    with pytest.raises(ValueError):
        ByteTrackTracker(count_point="feet")
