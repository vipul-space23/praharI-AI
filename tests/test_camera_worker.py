"""Pipeline wiring with fake detector/tracker: no YOLO, no real video needed."""

import threading

import numpy as np

from src.config import AppConfig
from src.core.types import Detection, Track
from src.pipeline.camera_worker import CameraWorker
from src.sources.video_source import Frame

W, H = 200, 200
# Horizontal line across the middle; IN side is the bottom half.
CFG = AppConfig(cameras=[{
    "id": "cam1", "source": "unused.mp4",
    "lines": [{"id": "E1", "a": [0.0, 0.5], "b": [1.0, 0.5], "in_point": [0.5, 0.9]}],
}], counting={"min_distance_px": 8, "cooldown_frames": 10})


class FakeDetector:
    def detect(self, frame):
        return [Detection(0, 0, 1, 1, 0.9)]


class ScriptedTracker:
    """Returns one person walking through the given y positions."""

    def __init__(self, ys):
        self.ys = list(ys)

    def update(self, detections):
        return [Track(1, 100.0, self.ys.pop(0), (90, 0, 110, 0))] if self.ys else []


class FakeSource:
    live = False
    connected = False
    fps = 25.0

    def __init__(self, n):
        self.n = n

    def frames(self, stop):
        for i in range(1, self.n + 1):
            if stop.is_set():
                return
            yield Frame(np.zeros((H, W, 3), np.uint8), i, float(i))


def make_worker(ys, on_event, **kw):
    return CameraWorker(CFG.camera("cam1"), CFG, on_event=on_event, detector=FakeDetector(),
                        tracker=ScriptedTracker(ys), source=FakeSource(len(ys)), **kw)


def test_walk_in_emits_one_event_with_camera_id():
    events = []
    w = make_worker([40, 70, 130, 160], events.append, render=False)
    w.run(threading.Event())
    assert [(e.camera_id, e.line_id, e.direction) for e in events] == [("cam1", "E1", "in")]
    assert w.totals() == (1, 0, 1)
    assert w.frames_processed == 4


def test_line_scaled_to_frame_size():
    w = make_worker([40], lambda e: None, render=False)
    w.run(threading.Event())
    c = w.counters[0]
    assert (c.a, c.b) == ((0.0, 100.0), (200.0, 100.0))


def test_broken_event_handler_does_not_stop_counting():
    def boom(e):
        raise RuntimeError("redis down")

    w = make_worker([40, 160, 40], boom, render=False)
    w.run(threading.Event())
    assert w.frames_processed == 3
    assert w.totals()[0] == 1


def test_summary_shows_each_line():
    w = make_worker([40, 160], lambda e: None, render=False)
    w.run(threading.Event())
    assert "E1: in=1 out=0" in w.summary()


def test_panel_grows_with_number_of_lines():
    from src.core.line_counter import LineCrossingCounter
    from src.pipeline import overlay

    img = np.zeros((400, 400, 3), np.uint8)
    one = [LineCrossingCounter((0, 0), (10, 0), (5, 5), line_id="E1")]
    two = one + [LineCrossingCounter((0, 0), (10, 0), (5, 5), line_id="E2")]
    assert overlay.draw_counts(img, "cam", two, 0) > overlay.draw_counts(img, "cam", one, 0)


def test_render_produces_latest_frame():
    w = make_worker([40, 160], lambda e: None, render=True)
    w.run(threading.Event())
    img = w.latest_frame()
    assert img is not None and img.shape == (H, W, 3)


ZONE_CFG = AppConfig(cameras=[{
    "id": "cam1", "source": "unused.mp4",
    # Zone = bottom half of the frame, warn after 2 s
    "zones": [{"id": "Z1", "points": [[0.0, 0.5], [1.0, 0.5], [1.0, 1.0], [0.0, 1.0]],
               "loiter_seconds": 2}],
}])


class PersonAndCarDetector:
    """One person (top) and one car (in the zone) every frame."""

    def detect(self, frame):
        return [Detection(90, 10, 110, 50, 0.9, cls=0), Detection(80, 130, 120, 160, 0.9, cls=2)]


class EchoTracker:
    """Turns each detection into a track with a fixed ID per class (no real tracking)."""

    def update(self, detections):
        return [Track(d.cls + 1, (d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2,
                      (int(d.x1), int(d.y1), int(d.x2), int(d.y2)), d.cls) for d in detections]


def test_parked_car_raises_loiter_warning_and_people_stay_separate():
    people, vehicles = EchoTracker(), EchoTracker()
    n = 100  # 100 frames at 25 fps = 4 s of video
    w = CameraWorker(ZONE_CFG.camera("cam1"), ZONE_CFG, on_event=lambda e: None,
                     detector=PersonAndCarDetector(), tracker=people, vehicle_tracker=vehicles,
                     source=FakeSource(n), render=True)
    results = []
    orig = w.process
    w.process = lambda f: results.append(orig(f)) or results[-1]
    w.run(threading.Event())

    z = w.zones[0]
    assert z.polygon[0] == (0.0, 100.0)  # scaled to frame size
    assert all(t.cls == 0 for r in results for t in r.tracks)  # lines only see people
    assert all(v.cls == 2 for r in results for v in r.vehicles)  # zones only see vehicles
    starts = [e for r in results for e in r.loiter_events if e.kind == "start"]
    assert len(starts) == 1 and starts[0].zone_id == "Z1"  # one warning, not one per frame
    assert z.alarm and "Z1: vehicles=1 loitering=1" in w.summary()
    assert w.latest_frame() is not None  # zone + warning drawing ran without errors


def test_no_zones_means_no_vehicle_tracker():
    w = make_worker([40], lambda e: None, render=False)
    assert w.vehicle_tracker is None
