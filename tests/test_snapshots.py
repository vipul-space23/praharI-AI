"""Zone snapshots: targets, colour check, once-per-zone saving, log line, worker wiring."""

import json
import threading

import cv2
import numpy as np
import pytest

from src.config import AppConfig, ZoneConfig
from src.core.types import Detection, Track
from src.pipeline.camera_worker import CameraWorker
from src.snapshots.capture import SnapshotTaker, SnapshotZone
from src.snapshots.color import vehicle_color
from src.snapshots.targets import parse_target
from src.sources.video_source import Frame, youtube_time_url

W, H = 200, 200
SQUARE = [(0, 0), (100, 0), (100, 100), (0, 100)]  # zone = top-left quarter
BOX = (20, 20, 80, 80)

# BGR colours
RED, BLUE, WHITE = (0, 0, 220), (220, 60, 0), (240, 240, 240)


def image_with_box(color):
    img = np.zeros((H, W, 3), np.uint8)
    x1, y1, x2, y2 = BOX
    img[y1:y2, x1:x2] = color
    return img


def car(tid=1, x=50.0, y=50.0, cls=2):
    return Track(tid, x, y, BOX, cls)


# ---------- targets ----------

@pytest.mark.parametrize("text,cls,color", [
    ("truck", 7, None), ("bus", 5, None), ("Red Car", 2, "red"), ("blue car", 2, "blue"),
    ("motorbike", 3, None),
])
def test_parse_target(text, cls, color):
    t = parse_target(text)
    assert (t.cls, t.color) == (cls, color)


# "person" is not a zone target: people are saved by lines (snapshot.persons)
@pytest.mark.parametrize("bad", ["plane", "green car", "red", "big red car", "person"])
def test_parse_target_rejects_unknown(bad):
    with pytest.raises(ValueError):
        parse_target(bad)


def test_config_rejects_unknown_snapshot_target():
    tri = [(0.1, 0.1), (0.2, 0.1), (0.2, 0.2)]
    assert ZoneConfig(points=tri, snapshot=["truck", "red car"]).snapshot == ["truck", "red car"]
    with pytest.raises(ValueError):
        ZoneConfig(points=tri, snapshot=["plane"])


# ---------- colour ----------

@pytest.mark.parametrize("bgr,expected", [(RED, "red"), (BLUE, "blue"), (WHITE, None),
                                          ((30, 30, 30), None)])
def test_vehicle_color(bgr, expected):
    assert vehicle_color(image_with_box(bgr), BOX) == expected


# ---------- capture ----------

def make_taker(tmp_path, targets, link=None, min_frames=1):
    return SnapshotTaker("cam2", [SnapshotZone("Z1", SQUARE, [parse_target(t) for t in targets])],
                         tmp_path, "https://www.youtube.com/live/abc", video_link=link,
                         min_frames=min_frames)


def read_log(tmp_path, name=None):
    """Log lines from persons.jsonl + vehicles.jsonl (or just one of them)."""
    names = [name] if name else ["persons.jsonl", "vehicles.jsonl"]
    out = []
    for n in names:
        p = tmp_path / n
        if p.exists():
            out += [json.loads(line) for line in p.read_text().splitlines()]
    return out


def test_saves_once_per_thing_per_zone(tmp_path):
    taker = make_taker(tmp_path, ["truck"])
    img = image_with_box(WHITE)
    truck = car(cls=7)
    for i in range(5):  # same truck stays inside for 5 frames
        taker.update(img, 1_700_000_000.0 + i, i, [truck])
    assert taker.saved == 1
    assert len(list((tmp_path / "vehicles").glob("*.jpg"))) == 1
    taker.update(img, 1_700_000_010.0, 10, [car(tid=2, cls=7)])  # a different truck
    assert taker.saved == 2


def test_outside_zone_or_wrong_class_is_ignored(tmp_path):
    taker = make_taker(tmp_path, ["truck"])
    img = image_with_box(WHITE)
    taker.update(img, 1.0, 1, [car(cls=7, x=150, y=150), car(tid=2, cls=5)])
    assert taker.saved == 0


def test_colour_target_only_saves_that_colour(tmp_path):
    taker = make_taker(tmp_path, ["red car"])
    taker.update(image_with_box(BLUE), 1.0, 1, [car(tid=1)])
    assert taker.saved == 0
    taker.update(image_with_box(RED), 2.0, 2, [car(tid=2)])
    assert taker.saved == 1
    assert read_log(tmp_path)[0]["object"] == "red car"


def test_waits_min_frames_before_saving(tmp_path):
    taker = make_taker(tmp_path, ["truck"], min_frames=5)
    img = image_with_box(WHITE)
    for i in range(4):
        taker.update(img, float(i), i, [car(cls=7)])
    assert taker.saved == 0  # seen only 4 times
    taker.update(img, 5.0, 5, [car(cls=7)])
    assert taker.saved == 1


def test_one_wrong_truck_guess_is_outvoted(tmp_path):
    """car, car, truck, car, car -> it is a car: no truck picture."""
    taker = make_taker(tmp_path, ["truck"], min_frames=5)
    img = image_with_box(WHITE)
    for i, cls in enumerate([2, 2, 7, 2, 2, 2, 7, 2]):
        taker.update(img, float(i), i, [car(cls=cls)])
    assert taker.saved == 0


def test_mostly_truck_is_saved_as_truck(tmp_path):
    taker = make_taker(tmp_path, ["truck"], min_frames=5)
    img = image_with_box(WHITE)
    for i, cls in enumerate([7, 2, 7, 7, 7]):
        taker.update(img, float(i), i, [car(cls=cls)])
    assert taker.saved == 1
    assert read_log(tmp_path)[0]["object"] == "truck"


def test_log_line_has_camera_zone_object_time_and_links(tmp_path):
    link = lambda ts, idx: {"video_time_url": youtube_time_url("abc", ts - 90, ts)}
    taker = make_taker(tmp_path, ["bus"], link)
    taker.update(image_with_box(WHITE), 1_764_234_660.0, 7, [car(tid=12, cls=5)])
    rec = read_log(tmp_path)[0]
    assert rec["camera"] == "cam2" and rec["zone"] == "Z1" and rec["object"] == "bus"
    assert rec["track_id"] == 12
    assert rec["time"].startswith("2025-11-27T14:41:00")  # Asia/Kolkata
    assert rec["video_url"] == "https://www.youtube.com/live/abc"
    assert rec["video_time_url"] == "https://www.youtube.com/watch?v=abc&t=90s"
    assert cv2.imread(rec["image"]) is not None


def test_youtube_time_url_unknown_start():
    assert youtube_time_url("abc", None, 100.0) is None
    assert youtube_time_url("abc", 200.0, 100.0) is None


def test_youtube_time_url_none_when_stream_too_old_to_rewind():
    assert youtube_time_url("abc", 0.0, 11 * 3600) == "https://www.youtube.com/watch?v=abc&t=39600s"
    assert youtube_time_url("abc", 0.0, 13 * 3600) is None  # YouTube keeps only ~12 h


# ---------- worker wiring (fake detector/trackers, video file) ----------

class FakeDetector:
    def detect(self, frame):
        return [Detection(0, 0, 1, 1, 0.9, 7)]


class OneTrack:
    """One track; moves ``step`` px right on every frame (0 = stands still)."""

    def __init__(self, track, step=0.0):
        self.track = track
        self.step = step

    def update(self, detections):
        if not self.track:
            return []
        t = self.track
        self.track = Track(t.track_id, t.x + self.step, t.y, t.box, t.cls)
        return [t]


class FakeSource:
    live = False
    connected = False
    fps = 25.0

    def frames(self, stop):
        for i in range(1, 51):
            yield Frame(image_with_box(WHITE), i, 1_764_234_660.0 + i)


def run_worker(tmp_path, vehicle_tracker):
    cfg = AppConfig(snapshot_dir=str(tmp_path), cameras=[{
        "id": "cam1", "source": "data/demo.mp4", "snapshot": {"vehicles": True},
        "zones": [{"id": "Z1", "points": [[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]],
                   "snapshot": ["truck"]}],
    }])
    w = CameraWorker(cfg.camera("cam1"), cfg, detector=FakeDetector(), tracker=OneTrack(None),
                     vehicle_tracker=vehicle_tracker, source=FakeSource(), render=False)
    w.run(threading.Event())
    return read_log(tmp_path)


def test_worker_saves_moving_truck_with_video_time(tmp_path):
    # starts at x=10, moves 2 px per frame: passes 30 px of movement at frame 16, still in zone
    recs = run_worker(tmp_path, OneTrack(car(tid=3, x=10.0, cls=7), step=2.0))
    assert len(recs) == 1
    assert recs[0]["object"] == "truck" and recs[0]["video_time"] == "00:00:00"


def test_worker_ignores_vehicle_that_never_moves(tmp_path):
    """A red post box detected as 'car' stands still: no snapshot."""
    assert run_worker(tmp_path, OneTrack(car(tid=3, cls=7), step=0.0)) == []


# ---------- line crossings (people IN / OUT) ----------

from src.core.types import CrossingEvent  # noqa: E402


def line_taker(tmp_path, wanted):
    return SnapshotTaker("cam2", [], tmp_path, "https://www.youtube.com/live/abc",
                         lines={"E1": set(wanted)}, camera_name="Restaurant door")


def crossing(direction, tid=12, line="E1"):
    return CrossingEvent("cam2", line, tid, direction, 7, 1_764_234_660.0)


def test_crossing_in_saves_to_persons_in_with_full_log(tmp_path):
    taker = line_taker(tmp_path, ["in", "out"])
    rec = taker.crossing(image_with_box(WHITE), 7, crossing("in"), car(tid=12, cls=0))
    assert rec is not None
    assert len(list((tmp_path / "persons" / "in").glob("*.jpg"))) == 1
    logged = read_log(tmp_path)[0]
    assert logged["type"] == "line" and logged["direction"] == "in" and logged["line"] == "E1"
    assert logged["camera"] == "cam2" and logged["camera_name"] == "Restaurant door"
    assert logged["track_id"] == 12
    assert logged["time"].startswith("2025-11-27T14:41:00")
    assert logged["video_url"] == "https://www.youtube.com/live/abc"
    assert "persons/in/cam2_E1_in_" in logged["image"]


def test_crossing_out_goes_to_persons_out(tmp_path):
    taker = line_taker(tmp_path, ["in", "out"])
    taker.crossing(image_with_box(WHITE), 7, crossing("out"), car(cls=0))
    assert len(list((tmp_path / "persons" / "out").glob("*.jpg"))) == 1


def test_line_with_only_in_ignores_out_and_other_lines(tmp_path):
    taker = line_taker(tmp_path, ["in"])
    img = image_with_box(WHITE)
    assert taker.crossing(img, 7, crossing("out"), car(cls=0)) is None
    assert taker.crossing(img, 7, crossing("in", line="E2"), car(cls=0)) is None
    assert taker.saved == 0


def test_crossing_without_track_box_still_saves(tmp_path):
    taker = line_taker(tmp_path, ["in"])
    assert taker.crossing(image_with_box(WHITE), 7, crossing("in"), None) is not None


def test_zone_log_has_type_zone(tmp_path):
    taker = make_taker(tmp_path, ["bus"])
    taker.update(image_with_box(WHITE), 1.0, 1, [car(cls=5)])
    assert read_log(tmp_path)[0]["type"] == "zone"


class WalkingPerson:
    """One person walking down through the given y positions."""

    def __init__(self, ys):
        self.ys = list(ys)

    def update(self, detections):
        if not self.ys:
            return []
        y = self.ys.pop(0)
        return [Track(1, 100.0, y, (90, int(y) - 20, 110, int(y) + 20), 0)]


def test_worker_saves_person_crossing_line_in(tmp_path):
    cfg = AppConfig(snapshot_dir=str(tmp_path), cameras=[{
        "id": "cam1", "name": "Shop", "source": "data/demo.mp4", "snapshot": {"persons": True},
        "lines": [{"id": "E1", "a": [0.0, 0.5], "b": [1.0, 0.5], "in_point": [0.5, 0.9],
                   "snapshot": ["in"]}],
    }], counting={"min_distance_px": 8, "cooldown_frames": 10, "min_move_px": 0})
    ys = [40, 70, 130, 160] + [160] * 46  # walks from top (OUT side) to bottom (IN side)
    w = CameraWorker(cfg.camera("cam1"), cfg, detector=FakeDetector(), tracker=WalkingPerson(ys),
                     source=FakeSource(), render=False)
    w.run(threading.Event())
    recs = read_log(tmp_path)
    assert [(r["type"], r["line"], r["direction"], r["camera_name"]) for r in recs] == [
        ("line", "E1", "in", "Shop")]
    assert recs[0]["video_time"] == "00:00:00"


# ---------- camera switch: snapshot: {persons, vehicles} ----------

def worker_for(switch=None, line_snapshot="unset", zone_snapshot=(), tmp_path=None):
    line = {"id": "E1", "a": [0.0, 0.5], "b": [1.0, 0.5], "in_point": [0.5, 0.9]}
    if line_snapshot != "unset":
        line["snapshot"] = line_snapshot
    cam = {"id": "cam1", "source": "data/demo.mp4", "lines": [line],
           "zones": [{"id": "Z1", "points": [[0, 0], [1, 0], [1, 1]],
                      "snapshot": list(zone_snapshot)}]}
    if switch is not None:
        cam["snapshot"] = switch
    cfg = AppConfig(cameras=[cam], snapshot_dir=str(tmp_path or "snapshots"))
    return CameraWorker(cfg.camera("cam1"), cfg, detector=FakeDetector(), tracker=OneTrack(None),
                        source=FakeSource(), render=False)


def test_new_camera_has_snapshots_off():
    w = worker_for(None, "unset", ["truck"])
    assert not w.camera.snapshot.persons and not w.camera.snapshot.vehicles
    assert w._build_snapshots(200, 200) is None


@pytest.mark.parametrize("switch,line,expected", [
    ({"persons": True}, "unset", {"in", "out"}),   # no line setting = IN + OUT
    ({"persons": True}, ["in"], {"in"}),           # only IN on this line
    ({"persons": True}, [], set()),                # this one line off
    ({"persons": False}, ["in", "out"], set()),    # persons off beats the line setting
    ({"vehicles": True}, ["in", "out"], set()),    # vehicles on does not save people
])
def test_line_snapshot_follows_persons_switch(switch, line, expected):
    w = worker_for(switch, line)
    assert w.line_snapshot(w.camera.lines[0]) == expected


def test_vehicles_switch_controls_zones(tmp_path):
    assert worker_for({"persons": True}, [], ["truck"], tmp_path)._build_snapshots(200, 200) is None
    taker = worker_for({"vehicles": True}, "unset", ["truck"], tmp_path)._build_snapshots(200, 200)
    assert [z.zone_id for z in taker.zones] == ["Z1"]
    assert taker.lines == {}  # persons still off: no line pictures


def test_old_true_false_switch_is_rejected():
    """The old 'snapshot: true' is gone: a clear error instead of a silent guess."""
    with pytest.raises(ValueError):
        AppConfig(cameras=[{"id": "c1", "source": "a.mp4", "snapshot": True}])


def test_save_keeps_help_on_top_and_new_lines_have_no_setting(tmp_path):
    from src.config import CONFIG_HELP, LineConfig, load_config, save_shapes

    path = tmp_path / "cameras.yaml"
    path.write_text("cameras:\n- id: c1\n  source: a.mp4\n  snapshot:\n    persons: true\n",
                    encoding="utf-8")
    save_shapes("c1", [LineConfig(id="E1", a=(0, 0.5), b=(1, 0.5), in_point=(0.5, 0.9))], [], path)
    text = path.read_text(encoding="utf-8")
    assert text.startswith(CONFIG_HELP)
    assert "snapshot: null" not in text
    cam = load_config(path).camera("c1")
    assert cam.lines[0].snapshot is None and cam.snapshot.persons  # switch kept
    save_shapes("c1", cam.lines, [], path)  # saving twice: help written once
    assert path.read_text(encoding="utf-8").count("SNAPSHOTS (picture") == 1


# ---------- separate logs: persons.jsonl / vehicles.jsonl ----------

def test_line_crossing_logged_as_person_in_persons_jsonl(tmp_path):
    taker = line_taker(tmp_path, ["in"])
    taker.crossing(image_with_box(WHITE), 7, crossing("in"), car(cls=0))
    recs = read_log(tmp_path, "persons.jsonl")
    assert len(recs) == 1 and recs[0]["object"] == "person" and recs[0]["type"] == "line"
    assert not (tmp_path / "vehicles.jsonl").exists()


def test_zone_vehicle_logged_in_vehicles_jsonl(tmp_path):
    taker = make_taker(tmp_path, ["truck"])
    taker.update(image_with_box(WHITE), 1.0, 1, [car(cls=7)])
    assert len(read_log(tmp_path, "vehicles.jsonl")) == 1
    assert not (tmp_path / "persons.jsonl").exists()
