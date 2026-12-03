"""History-sheeters: people who are NOT allowed on campus. Seen on any camera -> RED CIRCLE + alert.

How it works:
    1. Photos go in data/history_sheeters/ (today copied by hand, later uploaded from a UI):
           data/history_sheeters/ramesh_kumar.jpg          one photo  -> name "ramesh_kumar"
           data/history_sheeters/suresh/front.jpg          a folder   -> name "suresh"
           data/history_sheeters/suresh/side.jpg              (several photos of one person)
    2. sync(): every NEW or CHANGED photo -> find the face -> 512 numbers (ArcFace)
       -> table history_sheeters. Photos already done are skipped (same file time + model).
       Deleted photos -> their rows are removed (person taken off the list).
    3. While a camera runs: each face on screen is compared with this list (check()).
       similarity >= match_at -> HIT -> RED CIRCLE on the face (on screen only).
    4. ONE alert per visit per camera (same rule as tracking: gone > revisit_after seconds,
       then back = a new alert):
         alert()        new row + ONE photo: only the FACE (not the whole frame), the clearest
                        one seen so far
         better_photo() while they stay on camera, a clearer face REPLACES that same photo
                        (still one photo per alert)
         end_alert()    when they leave: until time + how long they stayed

Tables (in faces.db, separate from the normal people tables; a sheeter may ALSO be stored as
a normal person there - that is fine):
    history_sheeters         one row per LIST PHOTO: id, name, photo, photo_mtime, embedding, model
    history_sheeter_alerts   one row per APPEARANCE (alert):
                             name, camera, seen_at / end_time (UTC), duration_sec, similarity,
                             snapshot (face photo), quality, face_px, list_photo (which list photo
                             matched), sheeter_id, face_id (normal person id, 0 = unknown), bbox
    history_sheeter_tracking (VIEW, the one to look at) in time order, LOCAL time:
                             name, camera, timestamp, until, duration_sec, similarity, quality,
                             snapshot, list_photo, face_id
                             -> SELECT * FROM history_sheeter_tracking

Photos: storage/faces/history_sheeter_alerts/<name>_<cam>_<YYYY-MM-DD_HH-MM-SS>.jpg + alerts.jsonl

Only the face model in use is searched (vectors of different models can't be compared).
Changing the model -> photos are embedded again on the next sync (automatic).
"""

import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.faces.db import FaceDB, now, utc
from src.paths import ROOT

log = logging.getLogger(__name__)

PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RED = (0, 0, 255)  # BGR
MIN_PIC_PX = 240  # small face photos are enlarged to this height (easier to look at)
BETTER_BY = 0.02  # a new face photo must be this much clearer (quality 0..1) to replace
_jsonl_lock = threading.Lock()  # several camera threads append to the same alerts.jsonl


def red_circle(img: np.ndarray, box: tuple[int, int, int, int],
               thickness: int = 4) -> tuple[tuple[int, int], int]:
    """Thick red circle around a face box (the history-sheeter mark on screen).
    Returns (centre, radius) so a label can be put above it."""
    x1, y1, x2, y2 = box
    centre = ((x1 + x2) // 2, (y1 + y2) // 2)
    radius = int(max(x2 - x1, y2 - y1) * 0.65)  # a bit bigger than the face
    cv2.circle(img, centre, radius, RED, thickness)
    return centre, radius


def save_face(pic: np.ndarray, path: Path) -> bool:
    """Save a face photo (enlarged if small). False if it could not be saved."""
    if pic is None or pic.size == 0:
        return False
    if pic.shape[0] < MIN_PIC_PX:
        scale = MIN_PIC_PX / pic.shape[0]
        pic = cv2.resize(pic, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return bool(cv2.imwrite(str(path), pic, [cv2.IMWRITE_JPEG_QUALITY, 92]))


SCHEMA = """
CREATE TABLE IF NOT EXISTS history_sheeters (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL,
    photo       TEXT    NOT NULL,
    photo_mtime REAL    NOT NULL,
    embedding   BLOB    NOT NULL,
    model       TEXT    NOT NULL,
    added_at    TEXT    NOT NULL,
    UNIQUE (photo, model)
);
CREATE TABLE IF NOT EXISTS history_sheeter_alerts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    sheeter_id  INTEGER NOT NULL,
    name        TEXT    NOT NULL,
    camera      TEXT    NOT NULL,
    seen_at     TEXT    NOT NULL,
    similarity  REAL    NOT NULL,
    snapshot    TEXT,
    face_id     INTEGER NOT NULL DEFAULT 0,
    bbox        TEXT
);
CREATE INDEX IF NOT EXISTS idx_sheeter_alerts_time ON history_sheeter_alerts(seen_at);
"""

# columns added later: older dbs get them when opened
NEW_COLUMNS = [
    ("end_time", "TEXT"),  # last time seen on this visit (UTC)
    ("duration_sec", "REAL"),  # how long they stayed in view
    ("quality", "REAL"),  # 0..1 quality of the snapshot face (see src/faces/quality.py)
    ("face_px", "INTEGER"),  # face size in the snapshot (pixels)
    ("list_photo", "TEXT"),  # which photo of the list matched
]

# The table to look at: every appearance of a history-sheeter, in time order, local time.
TRACKING_VIEW = """CREATE VIEW history_sheeter_tracking AS
SELECT name, camera,
       datetime(seen_at, 'localtime')    AS timestamp,
       datetime(end_time, 'localtime')   AS until,
       duration_sec,
       round(similarity, 3)              AS similarity,
       round(quality, 3)                 AS quality,
       snapshot, list_photo, face_id
FROM history_sheeter_alerts
ORDER BY seen_at, id"""


@dataclass(frozen=True)
class SheeterHit:
    sheeter_id: int  # row id of the best-matching list photo
    name: str
    similarity: float
    photo: str = ""  # that list photo (data/history_sheeters/...)


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)  # photos embedded now
    kept: int = 0  # photos already done
    removed: list[str] = field(default_factory=list)  # photos deleted from the folder
    no_face: list[str] = field(default_factory=list)  # photos where no face was found

    def __str__(self) -> str:
        return (f"history-sheeters sync: {len(self.added)} added, {self.kept} unchanged, "
                f"{len(self.removed)} removed, {len(self.no_face)} without a face")


def photo_key(path: Path, folder: Path) -> str:
    """How a photo is stored in the db: relative to the project folder when possible."""
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def name_of(path: Path, folder: Path) -> str:
    """data/history_sheeters/ramesh_kumar.jpg -> "ramesh_kumar";
    data/history_sheeters/suresh/side.jpg -> "suresh" (folder = one person)."""
    rel = path.relative_to(folder)
    return rel.parts[0] if len(rel.parts) > 1 else path.stem


def list_photos(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in PHOTO_TYPES)


def biggest(faces: list):
    """The main face of an enrolment photo = the biggest one."""
    return max(faces, key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]))


class HistorySheeters:
    """The list + matching + alerts. Thread-safe: uses the FaceDB lock (one db, many cameras)."""

    def __init__(self, db: FaceDB, alerts_dir: Path, match_at: float):
        self.db = db
        self.model = db.model
        self.alerts_dir = Path(alerts_dir)
        self.match_at = match_at  # similarity >= this = it is them
        self._cache: tuple[list[int], list[str], list[str], np.ndarray] | None = None
        with db.lock:
            db.conn.executescript(SCHEMA)
            cols = {r[1] for r in db.conn.execute("PRAGMA table_info(history_sheeter_alerts)")}
            for col, kind in NEW_COLUMNS:
                if col not in cols:
                    db.conn.execute(f"ALTER TABLE history_sheeter_alerts ADD COLUMN {col} {kind}")
            row = db.conn.execute("SELECT sql FROM sqlite_master WHERE type = 'view' "
                                  "AND name = 'history_sheeter_tracking'").fetchone()
            if not row or row[0] != TRACKING_VIEW:
                db.conn.execute("DROP VIEW IF EXISTS history_sheeter_tracking")
                db.conn.execute(TRACKING_VIEW)
            db.conn.commit()

    # ---------- the list ----------

    def needs_sync(self, folder: Path) -> bool:
        """True if some photo is new / changed / deleted (cheap: no face model needed)."""
        with self.db.lock:
            done = {r[0]: r[1] for r in self.db.conn.execute(
                "SELECT photo, photo_mtime FROM history_sheeters WHERE model = ?", (self.model,))}
        on_disk = {photo_key(p, folder): p.stat().st_mtime for p in list_photos(folder)}
        return on_disk != done

    def sync(self, folder: Path, engine) -> SyncReport:
        """Make the table match the folder. ``engine`` = FaceEngine (only used for new or
        changed photos; may be None when only deletions are left)."""
        folder = Path(folder)
        report = SyncReport()
        photos = list_photos(folder)
        with self.db.lock:
            done = {r[0]: r[1] for r in self.db.conn.execute(
                "SELECT photo, photo_mtime FROM history_sheeters WHERE model = ?", (self.model,))}
        keys = set()
        for p in photos:
            key, mtime = photo_key(p, folder), p.stat().st_mtime
            keys.add(key)
            if done.get(key) == mtime:
                report.kept += 1
                continue
            if engine is None:
                raise ValueError("new history-sheeter photos need a face engine to sync")
            img = cv2.imread(str(p))
            faces = engine.find(img) if img is not None else []
            if not faces:
                log.warning("history-sheeter photo %s: no face found, skipped", key)
                report.no_face.append(key)
                self._delete(key)  # an old version of this photo must not stay
                continue
            emb = biggest(faces).embedding.astype(np.float32)
            with self.db.lock:
                self.db.conn.execute(
                    "INSERT INTO history_sheeters (name, photo, photo_mtime, embedding, model, "
                    "added_at) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(photo, model) DO UPDATE SET "
                    "name = excluded.name, photo_mtime = excluded.photo_mtime, "
                    "embedding = excluded.embedding, added_at = excluded.added_at",
                    (name_of(p, folder), key, mtime, emb.tobytes(), self.model, now()))
                self.db.conn.commit()
            report.added.append(key)
        for key in set(done) - keys:  # photo deleted from the folder -> off the list
            self._delete(key)
            report.removed.append(key)
        self._cache = None
        log.info("%s (%d people on the list)", report, len(self.names()))
        return report

    def _delete(self, key: str) -> None:
        with self.db.lock:
            self.db.conn.execute("DELETE FROM history_sheeters WHERE photo = ? AND model = ?",
                                 (key, self.model))
            self.db.conn.commit()
        self._cache = None

    def _vectors(self) -> tuple[list[int], list[str], list[str], np.ndarray]:
        with self.db.lock:
            if self._cache is None:
                rows = self.db.conn.execute(
                    "SELECT id, name, photo, embedding FROM history_sheeters WHERE model = ? "
                    "ORDER BY id", (self.model,)).fetchall()
                matrix = (np.stack([np.frombuffer(r[3], dtype=np.float32) for r in rows])
                          if rows else np.zeros((0, 512), np.float32))
                self._cache = ([r[0] for r in rows], [r[1] for r in rows],
                               [r[2] for r in rows], matrix)
            return self._cache

    def names(self) -> list[str]:
        return sorted(set(self._vectors()[1]))

    def __len__(self) -> int:
        return len(self._vectors()[0])

    # ---------- matching ----------

    def check(self, embedding: np.ndarray) -> SheeterHit | None:
        """Is this face (512 numbers, length 1) on the list? Best photo of all decides."""
        ids, names, photos, matrix = self._vectors()
        if not ids:
            return None
        sims = matrix @ (embedding / max(float(np.linalg.norm(embedding)), 1e-9))
        i = int(np.argmax(sims))
        if float(sims[i]) < self.match_at:
            return None
        return SheeterHit(ids[i], names[i], float(sims[i]), photos[i])

    # ---------- alerts ----------

    def alert(self, hit: SheeterHit, face_pic: np.ndarray, box: tuple[int, int, int, int],
              camera: str, ts: float, face_id: int = 0, quality: float = 0.0,
              face_px: int = 0) -> dict:
        """A new appearance: ONE face photo (``face_pic`` = the clearest face so far, only the
        face, not the whole frame) + a row + a JSON line. ``ts`` = unix seconds when seen.
        Returns the record; rec["alert_id"] is needed for better_photo() / end_alert()."""
        when = datetime.fromtimestamp(ts)  # local time, for the file name
        self.alerts_dir.mkdir(parents=True, exist_ok=True)
        safe_cam = "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(camera).stem)
        base = f"{hit.name}_{safe_cam}_{when:%Y-%m-%d_%H-%M-%S}"
        path, n = self.alerts_dir / f"{base}.jpg", 1
        while path.exists():  # never overwrite an older alert photo (same second)
            n += 1
            path = self.alerts_dir / f"{base}_{n}.jpg"
        snapshot = photo_key(path, self.alerts_dir) if save_face(face_pic, path) else ""
        if not snapshot:
            log.error("history-sheeter: cannot save snapshot %s", path)
        with self.db.lock:
            cur = self.db.conn.execute(
                "INSERT INTO history_sheeter_alerts (sheeter_id, name, camera, seen_at, "
                "end_time, duration_sec, similarity, snapshot, quality, face_px, list_photo, "
                "face_id, bbox) VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?)",
                (hit.sheeter_id, hit.name, camera, utc(ts), utc(ts), hit.similarity, snapshot,
                 round(quality, 3), face_px, hit.photo, face_id, json.dumps(list(box))))
            self.db.conn.commit()
            alert_id = cur.lastrowid
        rec = {"alert_id": alert_id, "time": utc(ts), "name": hit.name,
               "sheeter_id": hit.sheeter_id, "camera": camera,
               "similarity": round(hit.similarity, 3), "snapshot": snapshot,
               "quality": round(quality, 3), "face_px": face_px, "list_photo": hit.photo,
               "face_id": face_id, "bbox": list(box)}
        with _jsonl_lock, open(self.alerts_dir / "alerts.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        log.warning("HISTORY SHEETER %s on %s (similarity %.2f) -> %s",
                    hit.name, camera, hit.similarity, path.name)
        return rec

    def better_photo(self, alert_id: int, face_pic: np.ndarray, quality: float,
                     face_px: int = 0) -> bool:
        """Same appearance, clearer face: REPLACE the alert's photo (same file, same row).
        Returns True if replaced."""
        with self.db.lock:
            row = self.db.conn.execute(
                "SELECT snapshot, quality FROM history_sheeter_alerts WHERE id = ?",
                (alert_id,)).fetchone()
            if not row or not row[0] or quality <= (row[1] or 0.0) + BETTER_BY:
                return False
            if not save_face(face_pic, Path(row[0]) if Path(row[0]).is_absolute()
                             else ROOT / row[0]):
                return False
            self.db.conn.execute(
                "UPDATE history_sheeter_alerts SET quality = ?, face_px = ? WHERE id = ?",
                (round(quality, 3), face_px, alert_id))
            self.db.conn.commit()
        return True

    def end_alert(self, alert_id: int, end_ts: float) -> None:
        """They left (or the run ended): until time + how long they stayed."""
        with self.db.lock:
            row = self.db.conn.execute("SELECT seen_at FROM history_sheeter_alerts WHERE id = ?",
                                       (alert_id,)).fetchone()
            if not row:
                return
            start = datetime.fromisoformat(row[0]).timestamp()
            self.db.conn.execute(
                "UPDATE history_sheeter_alerts SET end_time = ?, duration_sec = ? WHERE id = ?",
                (utc(end_ts), round(max(0.0, end_ts - start), 1), alert_id))
            self.db.conn.commit()
