"""Face database (SQLite). Pure storage: no camera, no AI here.

    cameras    one row per camera / video file (id = "cam1" or "face.mp4", source, type)
    faces      one row per different person: first/last seen (time + camera), times seen,
               photo = ONE per person, saved the first time they are seen (image) + its quality
    templates  up to 5 vectors per person and model, each with its quality (0..1).
               Matching compares with ALL of them; the best one wins.
               Never averaged: a weak vector is only REPLACED when a clearly better one comes,
               so one wrong match can't slowly pollute a person.
               'model' = which AI made it. Vectors of different models can NOT be compared,
               so only vectors of the model in use are searched.
    tracking   (a VIEW, ONE row per appearance) person_id, camera, timestamp, snapshot
               cameras = "cam1, cam2, cam3", timestamps = "2026-11-28 18:00:03, ..." (local time)
    persons    (a VIEW, ONE row per person) person_id, times_seen, status, vector, snapshot
               status = 'not_found' (seen once) / 'found' (seen again), vector = best template
    sightings  ONE row per appearance (a person walking past = 1 row, not 1 per frame):
               status 'not_found' = new person stored, 'detected' = found, 'unsure' = maybe
               camera, start_time, end_time, duration_sec, frames_seen, best_quality, bbox,
               video_time = seconds into the video file (for files; live = since start)

All times are UTC ("2026-11-28T04:45:32+00:00"); show them in local time (IST) when printing.

Example: Ravi comes 10 times in a week -> 1 faces row, <= 5 templates, 10 sightings rows.
    "When did Ravi come?" = his sightings, sorted by start_time.

Embeddings (512 float32 numbers) are stored as bytes (BLOB): 512 x 4 = 2048 bytes per vector.
(faces.embedding = the first vector of that person, kept only so old dbs still work.)
"""

import sqlite3
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS cameras (
    id          TEXT PRIMARY KEY,
    source      TEXT,
    source_type TEXT,
    added_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS faces (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    embedding   BLOB    NOT NULL,
    first_seen  TEXT    NOT NULL,
    last_seen   TEXT    NOT NULL,
    times_seen  INTEGER NOT NULL DEFAULT 1,
    first_video TEXT,
    image       TEXT,
    image_quality REAL NOT NULL DEFAULT 0,
    last_camera TEXT,
    label       TEXT
);
CREATE TABLE IF NOT EXISTS sightings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    face_id     INTEGER NOT NULL REFERENCES faces(id),
    status      TEXT    NOT NULL CHECK (status IN ('not_found', 'detected', 'unsure')),
    similarity  REAL,
    video       TEXT,
    video_time  REAL,
    image       TEXT,
    seen_at     TEXT    NOT NULL,
    camera      TEXT,
    start_time  TEXT,
    end_time    TEXT,
    duration_sec REAL,
    frames_seen INTEGER,
    best_quality REAL,
    bbox        TEXT
);
CREATE INDEX IF NOT EXISTS idx_sightings_face ON sightings(face_id);
CREATE TABLE IF NOT EXISTS templates (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    face_id     INTEGER NOT NULL REFERENCES faces(id),
    embedding   BLOB    NOT NULL,
    quality     REAL    NOT NULL DEFAULT 0,
    image       TEXT,
    added_at    TEXT    NOT NULL,
    model       TEXT    NOT NULL DEFAULT 'buffalo_l'
);
CREATE INDEX IF NOT EXISTS idx_templates_face ON templates(face_id);
"""

# columns added after the first version: (table, column, type). Old dbs get them on open.
NEW_COLUMNS = [
    ("faces", "image_quality", "REAL NOT NULL DEFAULT 0"),
    ("faces", "last_camera", "TEXT"),
    ("faces", "label", "TEXT"),  # a name, if a human tags this person later
    ("sightings", "camera", "TEXT"),
    ("sightings", "start_time", "TEXT"),
    ("sightings", "end_time", "TEXT"),
    ("sightings", "duration_sec", "REAL"),
    ("sightings", "frames_seen", "INTEGER"),
    ("sightings", "best_quality", "REAL"),
    ("sightings", "bbox", "TEXT"),
    ("templates", "model", "TEXT NOT NULL DEFAULT 'buffalo_l'"),
]
# indexes on those columns (made after the columns exist)
NEW_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_sightings_camera ON sightings(camera);
CREATE INDEX IF NOT EXISTS idx_sightings_start ON sightings(start_time);
CREATE INDEX IF NOT EXISTS idx_templates_model ON templates(model);
"""

# "tracking" = ONE row per APPEARANCE: each time a person is seen = a new row with its own
# camera + timestamp (local time). Sorted by TIME: rows come in the order people appeared.
#     person_id  camera  timestamp            snapshot
#     1          cam1    2026-11-28 18:00:03  storage/faces/persons/person_0001_cam1_2026-11-28_18-00-03.jpg
#     2          cam1    2026-11-28 18:00:08  storage/faces/persons/person_0002_cam1_2026-11-28_18-00-08.jpg
#     1          cam2    2026-11-28 18:00:33  storage/faces/persons/person_0001_cam1_2026-11-28_18-00-03.jpg
# snapshot = that person's ONE photo (saved once, first time seen), the same on all their rows.
# A VIEW, not a copy: always up to date, no extra disk. UNSURE rows are left out (not sure
# it was them). Every detail (end time, similarity, box...) stays in the sightings table.
#     SELECT * FROM tracking
TRACKING_VIEW = """CREATE VIEW tracking AS
SELECT s.face_id                                AS person_id,
       s.camera                                 AS camera,
       datetime(s.start_time, 'localtime')      AS timestamp,
       f.image                                  AS snapshot
FROM sightings s JOIN faces f ON f.id = s.face_id
WHERE s.status != 'unsure' AND s.start_time IS NOT NULL
ORDER BY s.start_time, s.id"""

# "persons" = ONE row per person: how often seen, their vector, found or not, photo link.
#     person_id  times_seen  status     vector             snapshot
#     1          3           found      (2048 bytes)       storage/faces/persons/person_0001_cam1_2026-11-28_18-00-03.jpg
#     2          1           not_found  (2048 bytes)       storage/faces/persons/person_0002_cam1_2026-11-28_18-00-08.jpg
# times_seen = appearances in sightings (UNSURE left out), same count as in "tracking".
# status: seen once = 'not_found' (first time, stored as new); seen again = 'found'.
# vector = this person's BEST vector (highest quality of their up to 5 templates),
#          512 float32 numbers as bytes. Read it: np.frombuffer(vector, dtype=np.float32)
# snapshot = the person photo (saved once, first time seen), path from the project folder D:\project.
#     SELECT * FROM persons
PERSONS_VIEW = """CREATE VIEW persons AS
SELECT f.id                                                             AS person_id,
       (SELECT COUNT(*) FROM sightings s
        WHERE s.face_id = f.id AND s.status != 'unsure')                AS times_seen,
       CASE WHEN (SELECT COUNT(*) FROM sightings s
                  WHERE s.face_id = f.id AND s.status != 'unsure') > 1
            THEN 'found' ELSE 'not_found' END                           AS status,
       COALESCE((SELECT t.embedding FROM templates t WHERE t.face_id = f.id
                 ORDER BY t.quality DESC, t.id LIMIT 1), f.embedding)   AS vector,
       f.image                                                          AS snapshot
FROM faces f"""

VIEWS = {"tracking": TRACKING_VIEW, "persons": PERSONS_VIEW}

DIM = 512  # ArcFace gives 512 numbers
MAX_TEMPLATES = 5  # vectors kept per person (per model)
REPLACE_MARGIN = 0.05  # new vector must beat the worst stored one by this much to replace it
DEFAULT_MODEL = "buffalo_l"

ADDED, REPLACED, KEPT = "added", "replaced", "kept"  # what update_face did with the vector


def now() -> str:
    """Current time, UTC, e.g. '2026-11-28T04:45:32+00:00'."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def utc(ts: float) -> str:
    """Unix seconds (time.time()) -> UTC text, same format as now()."""
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")


def local_day_range(day: date) -> tuple[str, str]:
    """One LOCAL day (e.g. 28 Nov in IST) as a UTC [from, to) range, for searching by day."""
    start = datetime(day.year, day.month, day.day).astimezone()  # local midnight
    return (start.astimezone(timezone.utc).isoformat(timespec="seconds"),
            (start + timedelta(days=1)).astimezone(timezone.utc).isoformat(timespec="seconds"))


def _locked(method):
    """Run the method while holding the db lock (several camera threads share one db)."""
    def wrapper(self, *args, **kwargs):
        with self.lock:
            return method(self, *args, **kwargs)
    wrapper.__name__, wrapper.__doc__ = method.__name__, method.__doc__
    return wrapper


class FaceDB:
    """Thread-safe: every method holds ``lock``. Callers that read-then-write (matcher)
    hold ``lock`` around both steps, so two cameras never store the same new person twice.
    Vectors are cached in memory (re-read only after a change).
    ``model`` = the face model in use: only its vectors are searched / written."""

    def __init__(self, path: str | Path, model: str = DEFAULT_MODEL):
        if str(path) != ":memory:":  # ":memory:" = temporary db, used in tests
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.lock = threading.RLock()  # RLock: the same thread may take it again
        # timeout: another program (2nd terminal) may be writing: wait up to 10 s, don't fail
        self.conn = sqlite3.connect(str(path), check_same_thread=False, timeout=10)
        if str(path) != ":memory:":
            # WAL: one program can read while another writes (2 terminals, 1 db)
            self.conn.execute("PRAGMA journal_mode=WAL")
        self._upgrade_status_words()
        self.conn.executescript(SCHEMA)
        self._add_missing_columns()
        self._copy_old_vectors()
        self._cache: tuple[list[int], np.ndarray] | None = None
        self._version: int | None = None  # see all_embeddings

    # ---------- upgrades of old database files (run once, on open) ----------

    def _add_missing_columns(self) -> None:
        for table, col, kind in NEW_COLUMNS:
            cols = {r[1] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            if col not in cols:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {kind}")
        self.conn.executescript(NEW_INDEXES)
        for name, sql in VIEWS.items():
            row = self.conn.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'view' AND name = ?",
                (name,)).fetchone()
            if not row or row[0] != sql:  # missing or old: (re)make it, only then
                self.conn.execute(f"DROP VIEW IF EXISTS {name}")
                self.conn.execute(sql)
        self.conn.commit()

    def _copy_old_vectors(self) -> None:
        """Old databases had ONE vector per person (in faces.embedding) and no templates.
        Copy each one into templates once (quality 0 = unknown, so a good new one replaces it)."""
        has_templates = self.conn.execute("SELECT 1 FROM templates LIMIT 1").fetchone()
        has_faces = self.conn.execute("SELECT 1 FROM faces LIMIT 1").fetchone()
        if has_templates or not has_faces:
            return
        self.conn.execute(
            "INSERT INTO templates (face_id, embedding, quality, image, added_at, model) "
            f"SELECT id, embedding, 0, image, last_seen, '{DEFAULT_MODEL}' FROM faces")
        self.conn.commit()

    def _upgrade_status_words(self) -> None:
        """Old databases: status 'new' / 'known' (-> 'not_found' / 'detected'), or no 'unsure'
        allowed yet. SQLite cannot change a CHECK rule, so the table is copied once."""
        row = self.conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'sightings'").fetchone()
        if not row or "'unsure'" in row[0]:
            return
        self.conn.executescript("""
            ALTER TABLE sightings RENAME TO sightings_old;
            DROP INDEX IF EXISTS idx_sightings_face;
        """)
        self.conn.executescript(SCHEMA)
        self.conn.execute("""
            INSERT INTO sightings (id, face_id, status, similarity, video, video_time, image, seen_at)
            SELECT id, face_id, CASE status WHEN 'new' THEN 'not_found'
                                            WHEN 'known' THEN 'detected' ELSE status END,
                   similarity, video, video_time, image, seen_at
            FROM sightings_old""")
        self.conn.execute("DROP TABLE sightings_old")
        self.conn.commit()

    # ---------- read ----------

    @_locked
    def all_embeddings(self) -> tuple[list[int], np.ndarray]:
        """Every stored vector of the model in use: ([face id of each], matrix (N, 512)).
        One person with 3 vectors = 3 rows with the same id, e.g. ids [1, 1, 1, 2, 2].
        From memory after the first read. Re-read when ANOTHER program (e.g. a 2nd terminal
        running cam2) changed the db: SQLite's data_version tells us that, cheaply."""
        version = self.conn.execute("PRAGMA data_version").fetchone()[0]
        if version != self._version:  # another connection committed something
            self._cache, self._version = None, version
        if self._cache is None:
            rows = self.conn.execute(
                "SELECT face_id, embedding FROM templates WHERE model = ? ORDER BY face_id, id",
                (self.model,)).fetchall()
            if not rows:
                self._cache = ([], np.zeros((0, DIM), np.float32))
            else:
                self._cache = ([r[0] for r in rows],
                               np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows]))
        return self._cache

    @_locked
    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]

    @_locked
    def people_without_vectors(self) -> int:
        """People who have NO vector for the model in use (made with another model).
        They can't be recognised now -> warn the user (use --reset, or the old model)."""
        return self.conn.execute(
            "SELECT COUNT(*) FROM faces WHERE id NOT IN "
            "(SELECT face_id FROM templates WHERE model = ?)", (self.model,)).fetchone()[0]

    @_locked
    def template_count(self, face_id: int) -> int:
        """How many vectors this person has for the model in use (1..MAX_TEMPLATES)."""
        return self.conn.execute(
            "SELECT COUNT(*) FROM templates WHERE face_id = ? AND model = ?",
            (face_id, self.model)).fetchone()[0]

    @_locked
    def templates_of(self, face_id: int) -> list[tuple[int, float]]:
        """[(template id, quality), ...] of one person, oldest first (handy for checks/tests)."""
        return self.conn.execute(
            "SELECT id, quality FROM templates WHERE face_id = ? AND model = ? ORDER BY id",
            (face_id, self.model)).fetchall()

    @_locked
    def sightings_between(self, start: str, end: str, camera: str | None = None) -> list[dict]:
        """Every appearance with start_time in [start, end) (UTC text), oldest first."""
        sql = ("SELECT s.id, s.face_id, s.status, s.similarity, s.camera, s.start_time, "
               "s.end_time, s.duration_sec, s.image, f.label, f.first_seen "
               "FROM sightings s JOIN faces f ON f.id = s.face_id "
               "WHERE s.start_time >= ? AND s.start_time < ?")
        args: list = [start, end]
        if camera:
            sql += " AND s.camera = ?"
            args.append(camera)
        cur = self.conn.execute(sql + " ORDER BY s.start_time, s.id", args)
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r)) for r in cur.fetchall()]

    # ---------- write ----------

    @_locked
    def add_camera(self, camera_id: str, source: str = "", source_type: str = "") -> None:
        """Remember a camera / video file (once; later calls update its source)."""
        self.conn.execute(
            "INSERT INTO cameras (id, source, source_type, added_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET source = excluded.source, "
            "source_type = excluded.source_type",
            (camera_id, source, source_type, now()))
        self.conn.commit()

    @_locked
    def add_face(self, embedding: np.ndarray, video: str = "", image: str = "",
                 quality: float = 0.0) -> int:
        """Save a NEW person with their first vector. ``video`` = camera id / file name.
        Returns their id (1, 2, 3...)."""
        t = now()
        blob = embedding.astype(np.float32).tobytes()
        cur = self.conn.execute(
            "INSERT INTO faces (embedding, first_seen, last_seen, first_video, image, last_camera) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (blob, t, t, video, image, video),
        )
        face_id = cur.lastrowid
        self.conn.execute(
            "INSERT INTO templates (face_id, embedding, quality, image, added_at, model) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (face_id, blob, float(quality), None, t, self.model),
        )
        self.conn.commit()
        self._cache = None  # vectors changed
        return face_id

    @_locked
    def update_face(self, face_id: int, embedding: np.ndarray,
                    quality: float = 0.0, camera: str = "",
                    count_visit: bool = True, add_vector: bool = True) -> tuple[str, int]:
        """A KNOWN person was seen again. Always: last_seen, last_camera, times_seen
        (count_visit=False: same visit as before, so times_seen stays).
        add_vector=False: face not clear (tiny / blurry): vectors are NOT touched (KEPT),
        so bad faces never become part of the person.
        The vector itself:
            fewer than 5 stored            -> ADDED    (new template)
            5 stored, quality beats worst  -> REPLACED (worst one swapped out)
              by more than REPLACE_MARGIN
            otherwise                      -> KEPT     (vectors unchanged)
        Returns (what happened, template id; 0 if KEPT)."""
        t = now()
        self.conn.execute(
            "UPDATE faces SET last_seen = ?, times_seen = times_seen + ?, "
            "last_camera = COALESCE(NULLIF(?, ''), last_camera) WHERE id = ?",
            (t, 1 if count_visit else 0, camera, face_id))
        blob = embedding.astype(np.float32).tobytes()
        rows = self.conn.execute(
            "SELECT id, quality FROM templates WHERE face_id = ? AND model = ? "
            "ORDER BY quality, id", (face_id, self.model)).fetchall()  # worst first
        action, template_id = KEPT, 0
        if not add_vector:
            pass  # unclear face: only the visit is counted
        elif len(rows) < MAX_TEMPLATES:
            cur = self.conn.execute(
                "INSERT INTO templates (face_id, embedding, quality, added_at, model) "
                "VALUES (?, ?, ?, ?, ?)", (face_id, blob, float(quality), t, self.model))
            action, template_id = ADDED, cur.lastrowid
        elif quality > rows[0][1] + REPLACE_MARGIN:
            template_id = rows[0][0]
            self.conn.execute(
                "UPDATE templates SET embedding = ?, quality = ?, image = NULL, added_at = ? "
                "WHERE id = ?", (blob, float(quality), t, template_id))
            action = REPLACED
        self.conn.commit()
        if action != KEPT:
            self._cache = None  # vectors changed
        return action, template_id

    @_locked
    def profile_quality(self, face_id: int) -> float:
        """Quality of this person's profile photo (-1 = none yet)."""
        row = self.conn.execute("SELECT image, image_quality FROM faces WHERE id = ?",
                                (face_id,)).fetchone()
        if not row or not row[0]:
            return -1.0  # no photo yet: any photo is better
        return float(row[1])

    @_locked
    def image_of(self, face_id: int) -> str:
        """Path of this person's one photo ("" = none saved yet)."""
        row = self.conn.execute("SELECT image FROM faces WHERE id = ?", (face_id,)).fetchone()
        return (row[0] or "") if row else ""

    @_locked
    def set_image(self, face_id: int, image: str, quality: float = 0.0) -> None:
        """Profile photo of a person (their clearest face so far) + its quality."""
        self.conn.execute("UPDATE faces SET image = ?, image_quality = ? WHERE id = ?",
                          (image, float(quality), face_id))
        self.conn.commit()

    @_locked
    def add_sighting(self, face_id: int, status: str, similarity: float | None,
                     video: str, video_time: float, image: str, *,
                     start_time: str | None = None, end_time: str | None = None,
                     duration_sec: float | None = None, frames_seen: int | None = None,
                     best_quality: float | None = None, bbox: str | None = None) -> int:
        """One appearance. ``video`` = camera id / file name (also stored as ``camera``)."""
        t = now()
        cur = self.conn.execute(
            "INSERT INTO sightings (face_id, status, similarity, video, video_time, image, "
            "seen_at, camera, start_time, end_time, duration_sec, frames_seen, best_quality, "
            "bbox) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (face_id, status, similarity, video, video_time, image, t, video,
             start_time or t, end_time or t, duration_sec, frames_seen, best_quality, bbox),
        )
        self.conn.commit()
        return cur.lastrowid

    @_locked
    def close(self) -> None:
        self.conn.close()
