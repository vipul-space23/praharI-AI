"""History-sheeters (people NOT allowed): list sync, matching, alerts, red box once per visit.

    python -m pytest tests/test_history_sheeters.py -q

No GPU / face model: a fake engine turns a photo into a vector chosen by its pixel value.
"""

import json

import cv2
import numpy as np

from src.faces.db import FaceDB
from src.faces.history_sheeters import HistorySheeters, name_of
from src.faces.matcher import FaceMatcher, normalise


def vec(seed: int) -> np.ndarray:
    return normalise(np.random.default_rng(seed).standard_normal(512).astype(np.float32))


def near(v: np.ndarray, seed: int, noise: float = 0.3) -> np.ndarray:
    n = np.random.default_rng(seed).standard_normal(512).astype(np.float32)
    return normalise(v + noise * n / np.linalg.norm(n))


class _PhotoEngine:
    """engine.find(photo): photo filled with value k -> one face with vec(k). k = 0 -> no face."""

    def __init__(self):
        self.calls = 0

    def find(self, image):
        from src.faces.engine import Face
        self.calls += 1
        k = int(image[0, 0, 0])
        if k == 0:
            return []
        return [Face((10, 10, 90, 90), 0.9, vec(k))]


def photo(path, k: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((100, 100, 3), k, np.uint8))


def make(tmp_path, at: float = 0.5) -> tuple[FaceDB, HistorySheeters]:
    db = FaceDB(":memory:")
    return db, HistorySheeters(db, tmp_path / "alerts", at)


# ---------- the list ----------

def test_name_from_file_or_folder(tmp_path):
    assert name_of(tmp_path / "ramesh_kumar.jpg", tmp_path) == "ramesh_kumar"
    assert name_of(tmp_path / "suresh" / "side.jpg", tmp_path) == "suresh"


def test_sync_adds_skips_and_removes(tmp_path):
    folder = tmp_path / "history_sheeters"
    photo(folder / "ramesh.jpg", 11)
    photo(folder / "suresh" / "front.jpg", 22)
    photo(folder / "suresh" / "side.jpg", 23)
    db, hs = make(tmp_path)
    eng = _PhotoEngine()

    assert hs.needs_sync(folder)
    r = hs.sync(folder, eng)
    assert len(r.added) == 3 and eng.calls == 3
    assert hs.names() == ["ramesh", "suresh"] and len(hs) == 3

    assert not hs.needs_sync(folder)  # nothing changed: no model needed at start
    r = hs.sync(folder, eng)
    assert r.kept == 3 and not r.added and eng.calls == 3  # photos NOT embedded again

    (folder / "ramesh.jpg").unlink()  # ramesh taken off the list
    r = hs.sync(folder, None)  # only a deletion: works without a model
    assert r.removed and hs.names() == ["suresh"]


def test_photo_without_face_is_skipped(tmp_path):
    folder = tmp_path / "history_sheeters"
    photo(folder / "blank.jpg", 0)
    db, hs = make(tmp_path)
    r = hs.sync(folder, _PhotoEngine())
    assert r.no_face and len(hs) == 0


# ---------- matching ----------

def test_check_hits_only_people_on_the_list(tmp_path):
    folder = tmp_path / "history_sheeters"
    photo(folder / "ramesh.jpg", 11)
    db, hs = make(tmp_path, at=0.5)
    hs.sync(folder, _PhotoEngine())

    hit = hs.check(near(vec(11), 5))  # ramesh on CCTV (another photo of him)
    assert hit is not None and hit.name == "ramesh" and hit.similarity > 0.5
    assert hs.check(vec(99)) is None  # a stranger: no red box


# ---------- alerts ----------

def test_alert_saves_snapshot_row_and_json(tmp_path):
    folder = tmp_path / "history_sheeters"
    photo(folder / "ramesh.jpg", 11)
    db, hs = make(tmp_path)
    hs.sync(folder, _PhotoEngine())
    hit = hs.check(vec(11))
    frame = np.zeros((200, 300, 3), np.uint8)
    rec = hs.alert(hit, frame, (20, 30, 80, 100), "cam2", 1764500000.0, face_id=7)

    assert rec["name"] == "ramesh" and rec["camera"] == "cam2" and rec["face_id"] == 7
    pics = list((tmp_path / "alerts").glob("ramesh_cam2_*.jpg"))
    assert len(pics) == 1 and pics[0].as_posix() == rec["snapshot"]
    row = db.conn.execute("SELECT name, camera, snapshot FROM history_sheeter_tracking").fetchone()
    assert row == ("ramesh", "cam2", rec["snapshot"])
    lines = (tmp_path / "alerts" / "alerts.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["name"] == "ramesh"


# ---------- on a camera: red box, ONE alert per visit ----------

class _FakeEngine:
    """Camera frames: frame i -> boxes in script[i], all the same person (vector ``person``)."""

    def __init__(self, script, person):
        self.script, self.person, self.i, self.embedded = script, person, 0, 0

    def detect(self, image):
        from src.faces.engine import Face
        boxes = self.script[self.i] if self.i < len(self.script) else []
        self.i += 1
        return [Face(b, 0.9, None) for b in boxes]

    def embed(self, image, face):
        face.embedding, face.emb_norm = self.person.copy(), 20.0
        self.embedded += 1
        return face


def _camera(tmp_path, person: np.ndarray, gone_s: float) -> tuple[dict, FaceDB]:
    """A person on cam1 5 s, gone ``gone_s`` s, back 5 s. ramesh (vec 11) is on the list."""
    from src.faces.logger import FaceLogger
    from src.tools.run_faces import FaceRun

    folder = tmp_path / "history_sheeters"
    photo(folder / "ramesh.jpg", 11)
    db = FaceDB(":memory:")
    hs = HistorySheeters(db, tmp_path / "alerts", 0.5)
    hs.sync(folder, _PhotoEngine())
    box = (20, 20, 80, 80)
    script = [[box]] * 25 + [[]] * int(gone_s * 5) + [[box]] * 25
    rng = np.random.default_rng(0)
    frames = ((rng.integers(0, 255, (320, 320, 3), dtype=np.uint8), i * 0.2)
              for i in range(len(script)))
    run = FaceRun(_FakeEngine(script, person), FaceMatcher(db), FaceLogger(tmp_path, db),
                  min_face_px=20, revisit_after=10, sheeters=hs)
    return run.run(frames, "cam1", 5.0), db


def test_sheeter_on_camera_one_alert_per_visit(tmp_path):
    """ramesh stays 5 s -> ONE alert (not one per frame). Gone 60 s, back -> a 2nd alert.
    Each alert = ONE photo of only his FACE (not the 320x320 frame) + until / duration."""
    stats, db = _camera(tmp_path, near(vec(11), 3), gone_s=60)
    assert stats["sheeter_alerts"] == 2
    rows = db.conn.execute("SELECT name, camera, timestamp, until, duration_sec, quality, "
                           "snapshot, list_photo FROM history_sheeter_tracking").fetchall()
    assert [(r[0], r[1]) for r in rows] == [("ramesh", "cam1"), ("ramesh", "cam1")]
    for r in rows:
        assert r[2] and r[3] and r[4] is not None and r[5] > 0
        assert r[7].endswith("history_sheeters/ramesh.jpg")  # which list photo matched
        pic = cv2.imread(r[6])
        assert pic is not None and pic.shape[:2] != (320, 320)  # face only, not the frame
    pics = list((tmp_path / "alerts").glob("*.jpg"))
    assert len(pics) == 2  # one photo per appearance


def test_clearer_face_replaces_the_alert_photo(tmp_path):
    folder = tmp_path / "history_sheeters"
    photo(folder / "ramesh.jpg", 11)
    db, hs = make(tmp_path)
    hs.sync(folder, _PhotoEngine())
    hit = hs.check(vec(11))
    blurry = np.full((60, 50, 3), 40, np.uint8)
    clear = np.full((60, 50, 3), 200, np.uint8)
    rec = hs.alert(hit, blurry, (0, 0, 50, 60), "cam1", 1764500000.0, quality=0.2)
    assert not hs.better_photo(rec["alert_id"], clear, 0.21)  # hardly better: kept
    assert hs.better_photo(rec["alert_id"], clear, 0.6)  # clearly better: replaced
    assert len(list((tmp_path / "alerts").glob("*.jpg"))) == 1  # still ONE photo
    assert cv2.imread(rec["snapshot"]).mean() > 150  # it is the clear one now
    hs.end_alert(rec["alert_id"], 1764500012.0)
    row = db.conn.execute("SELECT quality, duration_sec FROM history_sheeter_alerts").fetchone()
    assert row == (0.6, 12.0)


def test_sheeter_gone_a_moment_is_still_one_alert(tmp_path):
    stats, _ = _camera(tmp_path, near(vec(11), 3), gone_s=2)
    assert stats["sheeter_alerts"] == 1


def test_normal_person_no_alert(tmp_path):
    stats, db = _camera(tmp_path, vec(42), gone_s=2)
    assert stats["sheeter_alerts"] == 0
    assert db.conn.execute("SELECT COUNT(*) FROM history_sheeter_alerts").fetchone()[0] == 0


def test_red_circle_drawn_for_sheeter():
    from src.faces.history_sheeters import SheeterHit
    from src.faces.tracker import FaceTrack, FaceTracker
    from src.tools.run_faces import _draw

    tracker = FaceTracker()
    tracker.tracks = [FaceTrack(1, (50, 50, 150, 150))]  # face centre (100, 100), radius 65
    img = np.zeros((300, 300, 3), np.uint8)
    out = _draw(img, tracker, {}, 1.0, "cam1", {1: SheeterHit(1, "ramesh", 0.8)})
    assert tuple(out[100, 35]) == (0, 0, 255)  # left of the circle: pure red
    assert tuple(out[165, 100]) == (0, 0, 255)  # bottom of the circle: pure red
    assert tuple(out[100, 100]) == (0, 0, 0)  # the face itself is not painted over


def test_sample_command_puts_random_captured_faces_on_the_list(tmp_path):
    from src.tools.history_sheeters import take_samples

    persons = tmp_path / "persons"
    for i in range(1, 11):
        photo(persons / f"person_{i:04d}_cam1_2026-11-30_11-51-5{i % 10}.jpg", i)
    folder = tmp_path / "history_sheeters"
    photo(folder / "real_person.jpg", 50)  # a real list photo: must stay
    photo(folder / "sample_9_person_0001.jpg", 1)  # an old sample: replaced

    picked = take_samples(persons, folder, 4)
    names = sorted(p.name for p in folder.iterdir())
    assert len(picked) == 4
    assert "real_person.jpg" in names and "sample_9_person_0001.jpg" not in names
    assert sum(n.startswith("sample_") for n in names) == 4
    assert all(n.split("_")[2] == "person" for n in names if n.startswith("sample_"))
