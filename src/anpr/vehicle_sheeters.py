"""Vehicle History Sheeters: a list of WANTED vehicles, found by their number plate.

How the list is made (folder data/history_sheeters_vehicles/):
    - photos: full vehicle photo with the plate clearly visible, any name, e.g. white_swift.jpg
      -> the plate is found + read with OCR and saved in the DB
    - plates.txt (optional): plate numbers typed by hand, one per line, '#' = comment
      e.g.  MH12AB1234

DB: storage/anpr/anpr.db, table vehicle_sheeters (one row per wanted plate).

Commands:
    python -m src.anpr.vehicle_sheeters sync     # read the folder -> DB (only new / changed photos)
    python -m src.anpr.vehicle_sheeters list     # show the wanted plates
    python -m src.anpr.vehicle_sheeters check AE67OS   # would this read match the list?
    python -m src.anpr.vehicle_sheeters alerts         # every time a wanted vehicle was seen
    python -m src.anpr.vehicle_sheeters alerts --plate AE670S --camera anpr3

Tracking table (easy to open in any SQLite viewer): view vehicle_sheeter_tracking
    name | camera | timestamp | until | duration_sec | similarity | quality | snapshot | list_photo | plate | track_id
"""

import argparse
import sqlite3
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from src.anpr import db
from src.anpr.plate_matcher import Match, PlateMatcher
from src.anpr.plate_rules import check_plate, clean_text
from src.paths import ROOT

LIST_DIR = ROOT / "data" / "history_sheeters_vehicles"
PLATES_FILE = "plates.txt"
PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS vehicle_sheeters (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    plate_text   TEXT NOT NULL,     -- cleaned plate, e.g. MH12AB1234 ('' = OCR could not read the photo)
    raw_text     TEXT,              -- what OCR read, e.g. 'MH 12 AB 1234'
    ocr_conf     REAL,              -- 1.0 for typed plates
    status       TEXT,              -- ok / partial / unreadable / not_found (no plate seen in the photo)
    added_by     TEXT NOT NULL,     -- photo / typed
    photo        TEXT,              -- file name in the list folder (NULL for typed plates)
    photo_mtime  REAL,              -- photo changed on disk -> read again
    added_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sheeter_plate ON vehicle_sheeters(plate_text);

CREATE TABLE IF NOT EXISTS vehicle_sheeter_alerts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id     TEXT NOT NULL,     -- e.g. anpr3
    camera_name   TEXT,
    track_id      INTEGER,           -- the vehicle's (stable) id on that camera
    vehicle_type  TEXT,              -- car / motorcycle / bus / truck
    wanted_plate  TEXT NOT NULL,     -- plate from the list, e.g. AE670S
    read_text     TEXT,              -- what the camera read, e.g. AE67OS
    diff          INTEGER,           -- 0 = exact, 1 = one character off
    ocr_conf      REAL,
    list_photo    TEXT,              -- list photo this plate came from, e.g. data/history_sheeters_vehicles/car2.jpg (NULL = typed)
    captured_at   TEXT NOT NULL,     -- real time of the alert, e.g. 2026-12-02 15:30:10
    video_time    TEXT,              -- video files only, e.g. 00:01:23.4
    scene_photo   TEXT,              -- full frame with the vehicle in a red box
    name          TEXT,              -- list photo name without .jpg (e.g. car2), or the plate if typed
    similarity    REAL,              -- 1.0 = exact, 0.833 = 1 char off in a 6-char plate
    until_at      TEXT,              -- real time the vehicle left (filled when it leaves)
    duration_sec  REAL               -- how long it stayed in view after the alert
);
CREATE INDEX IF NOT EXISTS idx_sheeter_alert_cam ON vehicle_sheeter_alerts(camera_id, captured_at);
CREATE INDEX IF NOT EXISTS idx_sheeter_alert_plate ON vehicle_sheeter_alerts(wanted_plate);
"""

# Easy-to-read table (same columns as the faces history_sheeter_tracking, + plate + track_id).
# Open storage/anpr/anpr.db in any SQLite viewer -> view vehicle_sheeter_tracking.
TRACKING_VIEW = """CREATE VIEW vehicle_sheeter_tracking AS
SELECT name,
       camera_id                AS camera,
       captured_at              AS timestamp,
       until_at                 AS until,
       duration_sec,
       round(similarity, 3)     AS similarity,
       round(ocr_conf, 3)       AS quality,
       scene_photo              AS snapshot,
       list_photo,
       wanted_plate             AS plate,
       track_id
FROM vehicle_sheeter_alerts
ORDER BY captured_at, id"""

ALERT_COLUMNS = ["camera_id", "camera_name", "track_id", "vehicle_type", "wanted_plate", "read_text", "diff",
                 "ocr_conf", "list_photo", "captured_at", "video_time", "scene_photo", "name", "similarity"]
NEW_ALERT_COLUMNS = {"name": "TEXT", "similarity": "REAL", "until_at": "TEXT", "duration_sec": "REAL"}


@dataclass
class PhotoRead:
    raw_text: str
    ocr_conf: float
    plate_text: str
    status: str  # ok / partial / unreadable / not_found


# A reader turns one photo (BGR image) into a PhotoRead. Real one = plate model + OCR; tests pass a fake.
Reader = Callable[[np.ndarray], PhotoRead]


def ensure_schema(con: sqlite3.Connection) -> None:
    """Tables + the tracking view. Older alert tables (from before) get the new columns, rows kept."""
    old = {r[1] for r in con.execute("PRAGMA table_info(vehicle_sheeter_alerts)")}
    con.executescript(SCHEMA)
    for col, kind in NEW_ALERT_COLUMNS.items():
        if old and col not in old:
            con.execute(f"ALTER TABLE vehicle_sheeter_alerts ADD COLUMN {col} {kind}")
    con.execute("DROP VIEW IF EXISTS vehicle_sheeter_tracking")  # always rebuilt = always the latest columns
    con.execute(TRACKING_VIEW)
    con.commit()


def connect(path: Path = db.DB_FILE) -> sqlite3.Connection:
    con = db.connect(path)
    ensure_schema(con)
    return con


def similarity(plate: str, diff: int) -> float:
    """1.0 = exact.  AE670S with 1 char off -> 1 - 1/6 = 0.833."""
    return round(1 - diff / max(1, len(plate)), 3)


def list_name(photo: str | None, plate: str) -> str:
    """'car2.jpg' -> 'car2'.  Typed plate (no photo) -> the plate itself."""
    return Path(photo).stem if photo else plate


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def read_typed(text: str) -> list[tuple[str, str]]:
    """plates.txt content -> [(plate_text, raw_line)]. Blank lines and '#' comments skipped, duplicates once.
    Example: 'MH 12 AB 1234  # white swift' -> [('MH12AB1234', 'MH 12 AB 1234')]."""
    out, seen = [], set()
    for line in text.splitlines():
        raw = line.split("#", 1)[0].strip()
        if not raw:
            continue
        plate, _ = check_plate(raw)
        if plate and plate not in seen:
            seen.add(plate)
            out.append((plate, raw))
    return out


def make_reader(plate_model: str = "models/plate_yolo11s.pt", plate_conf: float = 0.4) -> Reader:
    """The real reader: find the plate in the vehicle photo (YOLO), read it (PaddleOCR), clean it.
    Loaded only when photos need reading (models are slow to load)."""
    from src.anpr.plate_detector import PlateDetector
    from src.anpr.plate_ocr import PlateOCR

    detector = PlateDetector(str(ROOT / plate_model), conf=plate_conf)
    ocr = PlateOCR()

    def read(img: np.ndarray) -> PhotoRead:
        plate = detector.detect([img])[0]
        if plate is None:
            return PhotoRead("", 0.0, "", "not_found")
        x1, y1, x2, y2 = plate.box
        pad = max(2, (y2 - y1) // 8)  # a little margin so edge letters are not cut
        crop = img[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
        raw, conf = ocr.read(crop)
        text, status = check_plate(raw)
        return PhotoRead(raw, conf, text, status)

    return read


def sync(con: sqlite3.Connection, folder: Path, reader_factory: Callable[[], Reader]) -> dict:
    """Make the DB match the folder.
    - new / changed photo -> read it, save (or replace) its row
    - photo deleted       -> its row removed
    - plates.txt          -> typed rows replaced by the file's plates
    Returns counts, e.g. {'read': 2, 'kept': 3, 'removed': 0, 'typed': 1}."""
    import cv2

    folder.mkdir(parents=True, exist_ok=True)
    photos = {p.name: p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in PHOTO_TYPES}
    known = {r["photo"]: r for r in con.execute(
        "SELECT id, photo, photo_mtime FROM vehicle_sheeters WHERE added_by = 'photo'")}

    counts = {"read": 0, "kept": 0, "removed": 0, "typed": 0}
    reader: Reader | None = None
    for name, path in photos.items():
        mtime = path.stat().st_mtime
        old = known.get(name)
        if old is not None and old["photo_mtime"] == mtime:
            counts["kept"] += 1
            continue
        img = cv2.imread(str(path))
        if img is None:
            print(f"  skip {name}: not an image")
            continue
        if reader is None:
            reader = reader_factory()
        r = reader(img)
        values = (r.plate_text, r.raw_text, r.ocr_conf, r.status, mtime, now_text())
        if old is None:
            con.execute("INSERT INTO vehicle_sheeters (plate_text, raw_text, ocr_conf, status, photo_mtime, "
                        "added_at, added_by, photo) VALUES (?, ?, ?, ?, ?, ?, 'photo', ?)", values + (name,))
        else:
            con.execute("UPDATE vehicle_sheeters SET plate_text = ?, raw_text = ?, ocr_conf = ?, status = ?, "
                        "photo_mtime = ?, added_at = ? WHERE id = ?", values + (old["id"],))
        counts["read"] += 1

    for name, old in known.items():
        if name not in photos:
            con.execute("DELETE FROM vehicle_sheeters WHERE id = ?", (old["id"],))
            counts["removed"] += 1

    con.execute("DELETE FROM vehicle_sheeters WHERE added_by = 'typed'")
    plates_file = folder / PLATES_FILE
    if plates_file.exists():
        for plate, raw in read_typed(plates_file.read_text(encoding="utf-8")):
            con.execute("INSERT INTO vehicle_sheeters (plate_text, raw_text, ocr_conf, status, added_by, added_at) "
                        "VALUES (?, ?, 1.0, ?, 'typed', ?)", (plate, raw, check_plate(plate)[1], now_text()))
            counts["typed"] += 1

    con.commit()
    return counts


def list_rows(con: sqlite3.Connection) -> list[sqlite3.Row]:
    return con.execute("SELECT * FROM vehicle_sheeters ORDER BY added_by, photo, plate_text").fetchall()


def wanted_plates(con: sqlite3.Connection) -> list[str]:
    """Plates to watch for. Photos whose plate could not be read ('') are left out."""
    return [r[0] for r in con.execute(
        "SELECT DISTINCT plate_text FROM vehicle_sheeters WHERE plate_text != '' ORDER BY plate_text")]


def load_matcher(con: sqlite3.Connection, near_min_length: int = 6) -> PlateMatcher:
    """Read the wanted list from the DB ONCE -> in-memory PlateMatcher (no DB use while matching)."""
    return PlateMatcher(wanted_plates(con), near_min_length)


def insert_alert(con: sqlite3.Connection, row: dict) -> int:
    cur = con.execute(f"INSERT INTO vehicle_sheeter_alerts ({', '.join(ALERT_COLUMNS)}) "
                      f"VALUES ({', '.join('?' * len(ALERT_COLUMNS))})", [row.get(c) for c in ALERT_COLUMNS])
    con.commit()
    return cur.lastrowid


def end_alert(con: sqlite3.Connection, row_id: int, until: str, duration_sec: float) -> None:
    """Vehicle left: write when, and how long it stayed after the alert."""
    con.execute("UPDATE vehicle_sheeter_alerts SET until_at = ?, duration_sec = ? WHERE id = ?",
                (until, round(duration_sec, 1), row_id))
    con.commit()


def tracking_rows(con: sqlite3.Connection, plate: str | None = None, camera: str | None = None) -> list[sqlite3.Row]:
    """Rows of the vehicle_sheeter_tracking view, optionally for one plate / one camera."""
    sql, args = "SELECT * FROM vehicle_sheeter_tracking WHERE 1 = 1", []
    if plate:
        sql += " AND plate = ?"
        args.append(clean_text(plate))
    if camera:
        sql += " AND camera = ?"
        args.append(camera)
    return con.execute(sql, args).fetchall()


def delete_camera_alerts(con: sqlite3.Connection, camera_id: str) -> int:
    """Simulation reset (video files only), same as plate_reads."""
    cur = con.execute("DELETE FROM vehicle_sheeter_alerts WHERE camera_id = ?", (camera_id,))
    con.commit()
    return cur.rowcount


@dataclass
class Hit:
    match: Match
    hits: int     # reads of this vehicle that matched this wanted plate so far
    alert: bool   # True exactly once: the moment the vehicle is confirmed -> red alert + snapshot + DB row


class SheeterWatch:
    """Watches OCR reads during a run. All in memory; the DB is only read every reload_seconds.
    One alert per vehicle (track id). Needs confirm_reads matching reads first, so one bad read never alerts.

    Example (confirm_reads=2):
        w.on_read(20, 'AE67OS', t=81.0)  -> Hit(match AE670S diff 1, hits=1, alert=False)
        w.on_read(20, 'AE670S', t=81.4)  -> Hit(match AE670S diff 0, hits=2, alert=True)   <- ALERT
        w.on_read(20, 'AE670S', t=81.8)  -> Hit(..., hits=3, alert=False)                  already alerted
        w.on_read(21, 'ZZ9999', t=82.0)  -> None
    """

    def __init__(self, con: sqlite3.Connection, confirm_reads: int = 2, near_min_length: int = 6,
                 reload_seconds: float = 30.0, realert_seconds: float = 60.0, clock=time.monotonic):
        self.con, self.confirm_reads, self.near_min_length = con, confirm_reads, near_min_length
        self.reload_seconds, self.realert_seconds, self.clock = reload_seconds, realert_seconds, clock
        self.votes: dict[int, Counter] = defaultdict(Counter)  # track id -> {wanted plate: matching reads}
        self.alerted: dict[int, str] = {}                     # track id -> wanted plate (red on screen)
        self.last_alert: dict[str, float] = {}                # wanted plate -> t of its last alert
        self.open_alerts: dict[str, tuple[int, float, datetime]] = {}  # plate -> (alert row id, t, real time)
        self.reload()

    def reload(self) -> None:
        self.matcher = load_matcher(self.con, self.near_min_length)
        self.photos = {r[0]: r[1] for r in self.con.execute(
            "SELECT plate_text, photo FROM vehicle_sheeters WHERE plate_text != '' ORDER BY photo IS NOT NULL")}  # photo rows last = they win
        self.next_reload = self.clock() + self.reload_seconds

    def maybe_reload(self) -> None:
        """Cheap clock check every frame; touches the DB only every reload_seconds."""
        if self.clock() >= self.next_reload:
            before = len(self.matcher)
            self.reload()
            if len(self.matcher) != before:
                print(f"  Wanted list reloaded: {before} -> {len(self.matcher)} plates")

    def on_read(self, tid: int, text: str, t: float) -> Hit | None:
        m = self.matcher.match(text)
        if m is None:
            return None
        votes = self.votes[tid]
        votes[m.plate] += 1
        hits = votes[m.plate]
        if tid in self.alerted or hits < self.confirm_reads:
            return Hit(m, hits, False)
        self.alerted[tid] = m.plate
        last = self.last_alert.get(m.plate)
        self.last_alert[m.plate] = t
        if last is not None and t - last < self.realert_seconds:
            return Hit(m, hits, False)  # same car got a new id moments ago: red on screen, but no 2nd alert
        return Hit(m, hits, True)

    def plate_of(self, tid: int) -> str | None:
        """Wanted plate of a confirmed vehicle (draw it red), else None."""
        return self.alerted.get(tid)

    def opened(self, plate: str, row_id: int, t: float, stamp: datetime) -> None:
        """An alert row was saved: remember it, to fill 'until' + 'duration' when the vehicle leaves."""
        self.open_alerts[plate] = (row_id, t, stamp)

    def leave(self, tid: int, last_t: float) -> None:
        """Vehicle left (last seen at last_t): write until + duration on its alert row, drop its votes.
        A same-visit new id (no 2nd alert) extends the SAME row, so one visit = one row."""
        plate = self.alerted.get(tid)
        if plate in self.open_alerts:
            row_id, t0, stamp0 = self.open_alerts[plate]
            dur = max(0.0, last_t - t0)
            end_alert(self.con, row_id, f"{stamp0 + timedelta(seconds=dur):%Y-%m-%d %H:%M:%S}", dur)
        self.forget(tid)

    def forget(self, tid: int) -> None:
        """Drop a vehicle's votes. (last_alert is kept for realert_seconds.)"""
        self.votes.pop(tid, None)
        self.alerted.pop(tid, None)


def print_rows(rows: list[sqlite3.Row]) -> None:
    if not rows:
        print("List is empty. Put vehicle photos in", LIST_DIR, "and run: python -m src.anpr.vehicle_sheeters sync")
        return
    print(f"{'plate':<14}{'status':<11}{'conf':>5}  {'from':<6} photo / raw text")
    for r in rows:
        plate = r["plate_text"] or "(not read)"
        src = r["photo"] or r["raw_text"]
        print(f"{plate:<14}{r['status']:<11}{r['ocr_conf']:>5.2f}  {r['added_by']:<6} {src}")


def print_tracking(rows: list[sqlite3.Row]) -> None:
    if not rows:
        print("No history sheeter alerts yet.")
        return
    print(f"{'name':<12}{'plate':<12}{'camera':<10}{'track':>6}  {'timestamp':<20}{'until':<20}"
          f"{'dur_s':>6}{'sim':>7}{'qual':>6}  snapshot | list_photo")
    for r in rows:
        until = r["until"] or "(still in view)"
        dur = "" if r["duration_sec"] is None else f"{r['duration_sec']:.1f}"
        qual = "" if r["quality"] is None else f"{r['quality']:.2f}"
        print(f"{r['name'] or '':<12}{r['plate']:<12}{r['camera']:<10}{r['track_id'] or '':>6}  {r['timestamp']:<20}"
              f"{until:<20}{dur:>6}{r['similarity'] or 0:>7.3f}{qual:>6}  {r['snapshot']} | {r['list_photo'] or '(typed)'}")
    print(f"\n{len(rows)} alert(s). Same table in the DB: view vehicle_sheeter_tracking in {db.DB_FILE}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Vehicle History Sheeters (wanted plates)")
    ap.add_argument("command", choices=["sync", "list", "check", "alerts"])
    ap.add_argument("plate", nargs="?", help="for check: a plate as the camera might read it, e.g. AE67OS")
    ap.add_argument("--folder", type=Path, default=LIST_DIR)
    ap.add_argument("--plate", dest="only_plate", help="for alerts: only this plate, e.g. AE670S")
    ap.add_argument("--camera", help="for alerts: only this camera, e.g. anpr3")
    args = ap.parse_args()

    con = connect()
    if args.command == "alerts":
        print_tracking(tracking_rows(con, args.only_plate, args.camera))
        return
    if args.command == "check":
        if not args.plate:
            ap.error("check needs a plate, e.g.: python -m src.anpr.vehicle_sheeters check AE67OS")
        m = load_matcher(con).match(args.plate)
        if m is None:
            print(f"'{args.plate}' -> no match")
        else:
            kind = "exact match" if m.diff == 0 else f"near match ({m.diff} diff)"
            print(f"'{args.plate}' -> {kind}: {m.plate}  (HISTORY SHEETER VEHICLE)")
        return
    if args.command == "sync":
        from src.anpr.config import load_anpr_config
        s = load_anpr_config().settings
        counts = sync(con, args.folder, lambda: make_reader(s.plate_model, s.plate_conf))
        print(f"Synced {args.folder}: {counts}")
    rows = list_rows(con)
    print_rows(rows)
    bad = [r["photo"] for r in rows if r["added_by"] == "photo" and not r["plate_text"]]  # partial (foreign plate) is fine
    if bad:
        print("\nNo plate read (use a clearer photo, or type the plate in plates.txt):", ", ".join(bad))


if __name__ == "__main__":
    main()
