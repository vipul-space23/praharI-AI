
"""Face storage tests: several vectors (templates) per person, two thresholds (UNSURE).

    python -m pytest tests/test_faces.py -q
"""

import sqlite3

import numpy as np

from src.faces.db import ADDED, KEPT, MAX_TEMPLATES, REPLACED, FaceDB
from src.faces.matcher import DETECTED, NOT_FOUND, UNSURE, FaceMatcher, normalise


def vec(seed: int) -> np.ndarray:
    """A random length-1 vector. Different seeds = different 'people' (similarity ~0)."""
    return normalise(np.random.default_rng(seed).standard_normal(512).astype(np.float32))


def near(v: np.ndarray, seed: int, noise: float = 0.3) -> np.ndarray:
    """Another photo of the same person: v plus a little noise (similarity ~0.95)."""
    n = np.random.default_rng(seed).standard_normal(512).astype(np.float32)
    return normalise(v + noise * n / np.linalg.norm(n))


def at_sim(v: np.ndarray, sim: float, seed: int) -> np.ndarray:
    """A vector whose similarity with v is exactly ``sim`` (e.g. 0.38 = 'turned head')."""
    n = np.random.default_rng(seed).standard_normal(512).astype(np.float32)
    n = normalise(n - (n @ v) * v)  # make it 90 degrees to v
    return normalise(sim * v + np.sqrt(1 - sim * sim) * n)


# ---------- step 2: two thresholds ----------

def test_three_decisions():
    db = FaceDB(":memory:")
    m = FaceMatcher(db)  # found >= 0.45, new < 0.30
    ravi = vec(1)
    first = m.match(ravi, quality=0.5)
    assert first.status == NOT_FOUND and db.count() == 1

    r = m.match(at_sim(ravi, 0.80, 2), quality=0.5)
    assert r.status == DETECTED and r.face_id == first.face_id

    r = m.match(at_sim(ravi, 0.38, 3), quality=0.5)  # turned head
    assert r.status == UNSURE and r.face_id == first.face_id  # "maybe Ravi"
    assert db.count() == 1  # NOT stored as a 2nd person

    r = m.match(at_sim(ravi, 0.10, 4), quality=0.5)  # a stranger
    assert r.status == NOT_FOUND and db.count() == 2


def test_unsure_changes_nothing_in_db():
    db = FaceDB(":memory:")
    m = FaceMatcher(db)
    ravi = vec(1)
    fid = m.match(ravi, quality=0.5).face_id
    _, before = db.all_embeddings()
    assert m.match(at_sim(ravi, 0.35, 5), quality=0.9).unsure
    _, after = db.all_embeddings()
    assert np.array_equal(before, after)
    assert db.template_count(fid) == 1
    assert db.conn.execute("SELECT times_seen FROM faces").fetchone()[0] == 1


def test_peek_says_unsure_too():
    db = FaceDB(":memory:")
    m = FaceMatcher(db)
    ravi = vec(1)
    fid = m.match(ravi).face_id
    p = m.peek(at_sim(ravi, 0.40, 6))
    assert p.unsure and p.face_id == fid


def test_lines_in_wrong_order_rejected():
    import pytest
    with pytest.raises(ValueError):
        FaceMatcher(FaceDB(":memory:"), found_at=0.3, new_below=0.5)


def test_old_sightings_table_accepts_unsure(tmp_path):
    """A db made before UNSURE existed: its status rule is upgraded, old rows kept."""
    path = tmp_path / "faces.db"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE faces (id INTEGER PRIMARY KEY AUTOINCREMENT, embedding BLOB NOT NULL,
            first_seen TEXT NOT NULL, last_seen TEXT NOT NULL,
            times_seen INTEGER NOT NULL DEFAULT 1, first_video TEXT, image TEXT);
        CREATE TABLE sightings (id INTEGER PRIMARY KEY AUTOINCREMENT,
            face_id INTEGER NOT NULL REFERENCES faces(id),
            status TEXT NOT NULL CHECK (status IN ('not_found', 'detected')),
            similarity REAL, video TEXT, video_time REAL, image TEXT, seen_at TEXT NOT NULL);
    """)
    conn.execute("INSERT INTO faces (embedding, first_seen, last_seen) VALUES (?, 't', 't')",
                 (vec(1).tobytes(),))
    conn.execute("INSERT INTO sightings (face_id, status, seen_at) VALUES (1, 'detected', 't')")
    conn.commit()
    conn.close()

    db = FaceDB(path)
    db.add_sighting(1, UNSURE, 0.38, "v.mp4", 1.0, "x.jpg")
    statuses = [r[0] for r in db.conn.execute("SELECT status FROM sightings ORDER BY id")]
    assert statuses == ["detected", "unsure"]
    db.close()


def test_logger_unsure_goes_to_unsure_folder(tmp_path):
    from src.faces.logger import FaceLogger
    from src.faces.matcher import Match

    db = FaceDB(":memory:")
    fid = db.add_face(vec(1), quality=0.4)
    logger = FaceLogger(tmp_path, db)
    rec = logger.log(Match(UNSURE, fid, 0.38), _Track(0.9), "v.mp4")
    assert "/crops/unsure/maybe_0001_sim0.38_" in rec["image"]
    assert not rec["new_profile"] and db.profile_quality(fid) == -1.0  # profile untouched
    assert not (tmp_path / "crops" / "face_0001").exists()


# ---------- early store (person still on screen) ----------

def test_store_if_new_then_other_camera_finds_them():
    """cam1 stores Ravi while he is still on screen; cam2 (20 s later) finds him."""
    db = FaceDB(":memory:")
    m = FaceMatcher(db)
    ravi = vec(1)
    r1 = m.store_if_new(ravi, "cam1", quality=0.3)
    assert r1.status == NOT_FOUND and db.count() == 1
    r2 = m.store_if_new(near(ravi, 7), "cam2", quality=0.3)  # cam2: found, nothing stored
    assert r2.status == DETECTED and r2.face_id == r1.face_id
    assert db.count() == 1
    assert db.template_count(r1.face_id) == 1  # store_if_new never changes a found person


def test_confirm_new_adds_best_vector_but_not_a_visit():
    db = FaceDB(":memory:")
    m = FaceMatcher(db)
    fid = m.store_if_new(vec(1), "cam1", quality=0.2).face_id
    r = m.confirm_new(fid, near(vec(1), 3), quality=0.6, similarity=None, video="cam1")
    assert r.status == NOT_FOUND and r.face_id == fid
    assert r.template == "added 2/5"
    assert db.conn.execute("SELECT times_seen FROM faces").fetchone()[0] == 1  # same visit


def test_tracking_view_one_row_per_appearance():
    """Ravi: cam1, then cam2 30 s later, then cam3 30 s after that (+ 1 UNSURE, left out)
    -> 3 rows for Ravi, each with its own camera + timestamp (local time). All rows in TIME
    order (the order people appeared), so Sita's row comes between Ravi's."""
    from datetime import datetime

    from src.faces.db import utc

    db = FaceDB(":memory:")
    fid = db.add_face(vec(1), video="cam1")
    other = db.add_face(vec(2), video="cam1")
    db.set_image(fid, "storage/faces/persons/person_0001_cam1_2026-11-28_18-00-03.jpg", 0.8)
    t = datetime(2026, 11, 28, 18, 0, 3).astimezone().timestamp()  # 18:00:03 local
    # added out of order on purpose: rows must still be in time order
    db.add_sighting(fid, DETECTED, 0.97, "cam3", 0.0, "", start_time=utc(t + 60))
    db.add_sighting(fid, NOT_FOUND, None, "cam1", 0.0, "", start_time=utc(t))
    db.add_sighting(fid, DETECTED, 0.98, "cam2", 0.0, "", start_time=utc(t + 30))
    db.add_sighting(fid, UNSURE, 0.45, "cam2", 0.0, "", start_time=utc(t + 10))
    db.add_sighting(other, NOT_FOUND, None, "cam1", 0.0, "", start_time=utc(t + 5))

    rows = db.conn.execute("SELECT person_id, camera, timestamp, snapshot "
                           "FROM tracking").fetchall()
    snap = "storage/faces/persons/person_0001_cam1_2026-11-28_18-00-03.jpg"
    assert rows == [
        (fid, "cam1", "2026-11-28 18:00:03", snap),
        (other, "cam1", "2026-11-28 18:00:08", ""),  # came 2nd; no photo saved yet
        (fid, "cam2", "2026-11-28 18:00:33", snap),
        (fid, "cam3", "2026-11-28 18:01:03", snap),
    ]


def test_tracking_snapshot_is_that_persons_one_photo(tmp_path):
    """Real logger: Ravi on cam1, cam2, cam3 + Sita on cam1. Every tracking row points to
    THAT person's own photo, the file exists, and each person has exactly ONE photo."""
    from pathlib import Path

    from src.faces.logger import FaceLogger
    from src.faces.matcher import Match
    from src.paths import from_root

    db = FaceDB(":memory:")
    ravi = db.add_face(vec(1), video="cam1")
    sita = db.add_face(vec(2), video="cam1")
    logger = FaceLogger(tmp_path, db)
    logger.log(Match(NOT_FOUND, ravi, None), _Track(0.4), "cam1")
    logger.log(Match(NOT_FOUND, sita, None), _Track(0.5), "cam1")
    logger.log(Match(DETECTED, ravi, 0.9), _Track(0.7), "cam2")
    logger.log(Match(DETECTED, ravi, 0.9), _Track(0.6), "cam3")

    rows = db.conn.execute("SELECT person_id, camera, snapshot FROM tracking").fetchall()
    # same order as they were logged (time order)
    assert [(r[0], r[1]) for r in rows] == [(ravi, "cam1"), (sita, "cam1"), (ravi, "cam2"),
                                           (ravi, "cam3")]
    for pid, _, snap in rows:
        assert Path(snap).name.startswith(f"person_{pid:04d}_cam1_")  # their OWN photo
        assert from_root(snap).exists()  # the path really opens the photo
    assert len({r[2] for r in rows if r[0] == ravi}) == 1  # Ravi: same photo on every row
    assert len(list((tmp_path / "persons").iterdir())) == 2  # one photo per person


def test_persons_view_count_status_vector_snapshot():
    """Ravi seen on 3 cameras -> times_seen 3, 'found'. Sita seen once -> 'not_found'.
    vector = best template, snapshot = profile photo path. UNSURE is not counted."""
    db = FaceDB(":memory:")
    ravi = db.add_face(vec(1), video="cam1", quality=0.2)
    sita = db.add_face(vec(2), video="cam1", quality=0.3)
    best = near(vec(1), 9)
    db.update_face(ravi, best, quality=0.8, camera="cam2")  # Ravi's best vector now
    db.set_image(ravi, "storage/faces/crops/face_0001/profile.jpg", 0.8)
    db.add_sighting(ravi, NOT_FOUND, None, "cam1", 0.0, "")
    db.add_sighting(ravi, DETECTED, 0.9, "cam2", 0.0, "")
    db.add_sighting(ravi, DETECTED, 0.9, "cam3", 0.0, "")
    db.add_sighting(sita, NOT_FOUND, None, "cam1", 0.0, "")
    db.add_sighting(sita, UNSURE, 0.42, "cam2", 0.0, "")  # not sure: not counted

    rows = db.conn.execute("SELECT person_id, times_seen, status, vector, snapshot "
                           "FROM persons ORDER BY person_id").fetchall()
    assert [r[:3] for r in rows] == [(ravi, 3, "found"), (sita, 1, "not_found")]
    assert np.array_equal(np.frombuffer(rows[0][3], dtype=np.float32), best)
    assert np.array_equal(np.frombuffer(rows[1][3], dtype=np.float32), vec(2))
    assert rows[0][4] == "storage/faces/crops/face_0001/profile.jpg"
    assert rows[1][4] is None or rows[1][4] == ""  # no profile photo saved yet


# ---------- one person split into 2 tracks on the same camera ----------

class _FakeEngine:
    """Stands in for FaceEngine (no GPU / model): frame i -> the boxes in script[i].
    Every box belongs to the same person (same 512 numbers)."""

    def __init__(self, script: list[list[tuple[int, int, int, int]]], person: np.ndarray):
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


def _run_split_person(db: FaceDB, tmp_path, camera: str) -> dict:
    """Ravi on screen 25 frames as track A (box a). Frames 2-7 the tracker ALSO makes a 2nd
    track B for him (box b), which ends first: exactly what happened on cam1."""
    from src.faces.logger import FaceLogger
    from src.tools.run_faces import FaceRun

    a, b = (20, 20, 80, 80), (220, 220, 280, 280)
    script = [[a] + ([b] if 2 <= i <= 7 else []) for i in range(25)]
    rng = np.random.default_rng(0)
    frames = ((rng.integers(0, 255, (320, 320, 3), dtype=np.uint8), i * 0.2) for i in range(25))
    run = FaceRun(_FakeEngine(script, vec(1)), FaceMatcher(db), FaceLogger(tmp_path, db),
                  min_face_px=20)
    return run.run(frames, camera, 5.0)


def test_same_camera_split_track_is_still_new(tmp_path):
    db = FaceDB(":memory:")
    stats = _run_split_person(db, tmp_path, "cam1")
    assert stats[NOT_FOUND] == 1 and stats[DETECTED] == 0  # cam1: NEW, never FOUND
    assert db.count() == 1
    rows = db.conn.execute("SELECT status, camera FROM sightings").fetchall()
    assert rows == [("not_found", "cam1")]
    assert db.conn.execute("SELECT times_seen FROM faces").fetchone()[0] == 1


def test_next_camera_finds_split_person_once(tmp_path):
    db = FaceDB(":memory:")
    _run_split_person(db, tmp_path, "cam1")
    stats = _run_split_person(db, tmp_path, "cam2")
    assert stats[NOT_FOUND] == 0 and stats[DETECTED] == 1  # cam2: FOUND, nobody new
    assert db.count() == 1
    assert db.conn.execute("SELECT times_seen FROM faces").fetchone()[0] == 2  # 1 per camera


# ---------- 24/7: a visit ends when the person is GONE, then a new visit = a new row ----------

def _run_come_back(db: FaceDB, tmp_path, gone_s: float, revisit_after: float = 10.0) -> dict:
    """Ravi on cam1 for 5 s, gone for ``gone_s`` seconds, then back for 5 s (5 fps)."""
    from src.faces.logger import FaceLogger
    from src.tools.run_faces import FaceRun

    box = (20, 20, 80, 80)
    on = 25  # frames on screen each time (5 s)
    gone = int(gone_s * 5)
    script = [[box]] * on + [[]] * gone + [[box]] * on
    rng = np.random.default_rng(0)
    frames = ((rng.integers(0, 255, (320, 320, 3), dtype=np.uint8), i * 0.2)
              for i in range(len(script)))
    run = FaceRun(_FakeEngine(script, vec(1)), FaceMatcher(db), FaceLogger(tmp_path, db),
                  min_face_px=20, revisit_after=revisit_after)
    return run.run(frames, "cam1", 5.0)


def test_back_after_long_gap_is_a_new_row_detected(tmp_path):
    """24/7 bug fix: Ravi passes cam1, leaves, comes back 60 s later -> 2 rows:
    NEW first, then DETECTED. Before the fix the 2nd visit got NO row."""
    db = FaceDB(":memory:")
    stats = _run_come_back(db, tmp_path, gone_s=60)
    assert stats[NOT_FOUND] == 1 and stats[DETECTED] == 1
    assert db.count() == 1  # still ONE person
    rows = db.conn.execute("SELECT person_id, camera FROM tracking").fetchall()
    assert rows == [(1, "cam1"), (1, "cam1")]  # 2 visits = 2 rows
    statuses = [r[0] for r in db.conn.execute("SELECT status FROM sightings ORDER BY id")]
    assert statuses == ["not_found", "detected"]
    assert db.conn.execute("SELECT times_seen FROM faces").fetchone()[0] == 2
    assert len(list((tmp_path / "persons").iterdir())) == 1  # photo still saved ONCE


def test_gone_only_a_moment_is_the_same_visit(tmp_path):
    """Ravi lost for 2 s (turned away, tracker lost him) -> SAME visit: one row, still NEW,
    never DETECTED while he has not really left."""
    db = FaceDB(":memory:")
    stats = _run_come_back(db, tmp_path, gone_s=2)
    assert stats[NOT_FOUND] == 1 and stats[DETECTED] == 0
    assert db.conn.execute("SELECT COUNT(*) FROM sightings").fetchone()[0] == 1
    assert db.conn.execute("SELECT times_seen FROM faces").fetchone()[0] == 1


def test_revisit_after_setting(tmp_path):
    """Same 20 s gap: with --revisit-after 30 it is still the same visit (1 row)."""
    db = FaceDB(":memory:")
    stats = _run_come_back(db, tmp_path, gone_s=20, revisit_after=30)
    assert stats[NOT_FOUND] == 1 and stats[DETECTED] == 0
    assert db.conn.execute("SELECT COUNT(*) FROM sightings").fetchone()[0] == 1


def test_unclear_face_never_becomes_a_vector():
    db = FaceDB(":memory:")
    m = FaceMatcher(db)
    fid = m.match(vec(1), quality=0.5).face_id
    r = m.match(near(vec(1), 4), quality=0.1, learn=False)  # tiny / blurry face
    assert r.detected and r.template.startswith("kept")
    assert db.template_count(fid) == 1


# ---------- models, cameras, times ----------

def test_vectors_of_other_model_are_not_searched():
    """buffalo_l and antelopev2 numbers can't be compared: each db view only sees its own."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "faces.db"
        old = FaceDB(path, model="buffalo_l")
        old.add_face(vec(1))
        old.close()

        new = FaceDB(path, model="antelopev2")
        ids, _ = new.all_embeddings()
        assert ids == []  # buffalo_l vector not used
        assert new.people_without_vectors() == 1  # -> run_faces warns
        new.close()


def test_lines_per_model():
    from src.faces.matcher import lines_for
    assert lines_for("buffalo_l") == (0.45, 0.30)
    assert lines_for("antelopev2") == (0.50, 0.40)


def test_sighting_has_camera_and_times(tmp_path):
    from src.faces.logger import FaceLogger
    from src.faces.matcher import Match

    db = FaceDB(":memory:")
    db.add_camera("cam1", "rtsp://x", "live")
    fid = db.add_face(vec(1), video="cam1", quality=0.4)
    FaceLogger(tmp_path, db).log(Match(NOT_FOUND, fid, None), _Track(0.4), "cam1")
    row = db.conn.execute("SELECT camera, start_time, end_time, duration_sec, frames_seen, "
                          "bbox FROM sightings").fetchone()
    assert row[0] == "cam1"
    assert row[1].endswith("+00:00") and row[1] < row[2]  # UTC, start before end
    assert row[3] == 4.5 and row[4] == 12
    assert row[5].startswith("[")
    assert db.conn.execute("SELECT source_type FROM cameras WHERE id = 'cam1'").fetchone()[0] \
        == "live"


def test_search_by_local_day():
    from datetime import date, datetime

    from src.faces.db import local_day_range, utc

    db = FaceDB(":memory:")
    fid = db.add_face(vec(1))
    noon = datetime(2026, 11, 28, 12, 0).astimezone().timestamp()  # local noon
    for ts in (noon, noon + 3600, noon + 86400):  # 2 on 28 Nov, 1 on 29 Nov
        db.add_sighting(fid, DETECTED, 0.7, "cam1", 0.0, "", start_time=utc(ts),
                        end_time=utc(ts + 2))
    assert len(db.sightings_between(*local_day_range(date(2026, 11, 28)))) == 2
    assert len(db.sightings_between(*local_day_range(date(2026, 11, 29)))) == 1
    assert len(db.sightings_between(*local_day_range(date(2026, 11, 28)), camera="cam9")) == 0


# ---------- step 1: several vectors per person ----------

def test_new_person_gets_first_template():
    db = FaceDB(":memory:")
    fid = db.add_face(vec(1), quality=0.4)
    assert db.template_count(fid) == 1
    ids, matrix = db.all_embeddings()
    assert ids == [fid] and matrix.shape == (1, 512)


def test_adds_until_five_then_replaces_worst_only_if_better():
    db = FaceDB(":memory:")
    fid = db.add_face(vec(1), quality=0.30)
    for q in (0.35, 0.40, 0.45, 0.50):  # 2nd..5th vector
        action, tid = db.update_face(fid, vec(1), q)
        assert action == ADDED and tid > 0
    assert db.template_count(fid) == MAX_TEMPLATES

    # worse (or only a little better) than the worst 0.30 -> nothing changes
    assert db.update_face(fid, vec(1), 0.20) == (KEPT, 0)
    assert db.update_face(fid, vec(1), 0.33) == (KEPT, 0)  # 0.33 < 0.30 + margin 0.05

    # clearly better -> the 0.30 one is swapped out, still 5 vectors
    action, tid = db.update_face(fid, vec(1), 0.60)
    assert action == REPLACED
    qualities = sorted(q for _, q in db.templates_of(fid))
    assert qualities == [0.35, 0.40, 0.45, 0.50, 0.60]
    assert db.template_count(fid) == MAX_TEMPLATES


def test_times_seen_counts_every_visit_even_if_kept():
    db = FaceDB(":memory:")
    fid = db.add_face(vec(1), quality=0.9)
    for _ in range(7):
        db.update_face(fid, vec(1), 0.1)
    assert db.conn.execute("SELECT times_seen FROM faces WHERE id = ?",
                           (fid,)).fetchone()[0] == 8


def test_any_of_the_vectors_can_match():
    """Person 1 has a front vector and a side vector. A side photo matches via the side one."""
    db = FaceDB(":memory:")
    m = FaceMatcher(db)
    front, side = vec(10), vec(11)  # very different from each other
    first = m.match(front, quality=0.5)
    assert first.status == NOT_FOUND
    db.update_face(first.face_id, side, 0.5)  # pretend we learned the side view earlier

    r = m.match(near(side, 99), quality=0.2)
    assert r.status == DETECTED and r.face_id == first.face_id
    assert db.count() == 1


def test_wrong_match_does_not_change_existing_vectors():
    """Old code averaged every match in. Now a low quality match leaves the 5 vectors alone."""
    db = FaceDB(":memory:")
    m = FaceMatcher(db)
    a = vec(1)
    fid = m.match(a, quality=0.8).face_id
    for k in range(4):
        m.match(near(a, k), quality=0.8)
    _, before = db.all_embeddings()
    r = m.match(near(a, 50), quality=0.1)  # bad photo
    assert r.detected and r.template.startswith("kept")
    _, after = db.all_embeddings()
    assert np.array_equal(before, after)


def test_old_database_is_upgraded(tmp_path):
    """A faces.db from before templates existed: each person's one vector is copied over."""
    path = tmp_path / "faces.db"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE faces (id INTEGER PRIMARY KEY AUTOINCREMENT, embedding BLOB NOT NULL,
            first_seen TEXT NOT NULL, last_seen TEXT NOT NULL,
            times_seen INTEGER NOT NULL DEFAULT 1, first_video TEXT, image TEXT);
    """)
    for seed in (1, 2):
        conn.execute("INSERT INTO faces (embedding, first_seen, last_seen, image) "
                     "VALUES (?, 't', 't', 'p.jpg')", (vec(seed).tobytes(),))
    conn.commit()
    conn.close()

    db = FaceDB(path)
    ids, matrix = db.all_embeddings()
    assert ids == [1, 2]
    assert np.allclose(matrix[0], vec(1))
    assert db.templates_of(1) == [(1, 0.0)]  # quality 0 = unknown: first good vector replaces it
    db.close()

    db = FaceDB(path)  # opening again does not copy twice
    assert db.template_count(1) == 1
    db.close()


def test_profile_photo_quality():
    db = FaceDB(":memory:")
    fid = db.add_face(vec(1), quality=0.5)
    assert db.profile_quality(fid) == -1.0  # no photo yet
    db.set_image(fid, "profile.jpg", 0.4)
    assert db.profile_quality(fid) == 0.4


class _Face:
    size, score = 50, 0.9
    box = (10, 20, 50, 70)  # x1, y1, x2, y2 (logger saves it as the sighting's bbox)


class _Sample:
    def __init__(self, q: float):
        self.quality, self.video_time, self.face = q, 1.0, _Face()
        self.pic = np.full((50, 40, 3), 128, np.uint8)


class _Track:
    """Just enough of a FaceTrack for the logger."""
    track_id, first_time, last_time, samples = 3, 0.0, 2.0, [1, 2]
    first_wall, last_wall, frames_seen = 1764300000.0, 1764300004.5, 12  # 4.5 s visit

    def __init__(self, q: float):
        self._best = _Sample(q)

    def best_photo(self):
        return self._best


def test_logger_one_photo_per_person_saved_once(tmp_path):
    """First visit saves persons/person_0001_cam1_<time>.jpg. Later visits (even clearer)
    save NOTHING new and point to that same photo."""
    from src.faces.logger import FaceLogger
    from src.faces.matcher import Match

    db = FaceDB(":memory:")
    fid = db.add_face(vec(1), quality=0.4)
    logger = FaceLogger(tmp_path, db)
    folder = tmp_path / "persons"

    r1 = logger.log(Match(NOT_FOUND, fid, None), _Track(0.4), "cam1")
    photos = [p.name for p in folder.iterdir()]
    assert r1["new_profile"] and len(photos) == 1
    assert photos[0].startswith(f"person_{fid:04d}_cam1_") and photos[0].endswith(".jpg")
    r2 = logger.log(Match(DETECTED, fid, 0.8), _Track(0.7), "cam2")  # clearer: still kept
    r3 = logger.log(Match(DETECTED, fid, 0.8), _Track(0.2), "cam3")
    assert not r2["new_profile"] and not r3["new_profile"]
    assert [p.name for p in folder.iterdir()] == photos  # still ONE photo
    assert r1["image"] == r2["image"] == r3["image"] == db.image_of(fid)
    assert db.profile_quality(fid) == 0.4  # first photo kept
    assert not (tmp_path / "crops" / f"face_{fid:04d}").exists()  # no per-visit folder

