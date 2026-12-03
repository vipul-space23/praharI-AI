"""SQLite storage for ANPR: one row per vehicle.

File: storage/anpr/anpr.db     Table: plate_reads
"""

import sqlite3
from pathlib import Path

from src.paths import STORAGE_DIR

DB_FILE = STORAGE_DIR / "anpr" / "anpr.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS plate_reads (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id      TEXT NOT NULL,     -- from config/anpr.yaml, e.g. cam1
    camera_name    TEXT,              -- e.g. Main gate
    source         TEXT,              -- as written in anpr.yaml (file / rtsp with ${VARS} / youtube)
    track_id       INTEGER,
    vehicle_type   TEXT,              -- car / motorcycle / bus / truck
    plate_text     TEXT,              -- cleaned + fixed, e.g. KA02MN1828 ('' if none)
    raw_text       TEXT,              -- what OCR read, e.g. 'KA02MN 182G'
    ocr_conf       REAL,
    status         TEXT NOT NULL,     -- ok / partial / unreadable / not_found
    plate_check    TEXT,              -- has_plate / no_plate (clear view, no plate -> WARNING) / not_checked (hidden, blurry, far)
    clear_frames   INTEGER,           -- frames with a clear view of the vehicle
    plate_hint     REAL,              -- highest score of any plate-like box (0 = nothing at all)
    captured_at    TEXT NOT NULL,     -- real time of the best photo, e.g. 2026-12-01 12:55:44
    video_time     TEXT,              -- only for video files: position in the video, e.g. 00:00:12.4
    vehicle_photo  TEXT,
    plate_photo    TEXT,
    scene_photo    TEXT               -- full camera frame with the vehicle boxed
);
CREATE INDEX IF NOT EXISTS idx_plate ON plate_reads(plate_text);
CREATE INDEX IF NOT EXISTS idx_camera_time ON plate_reads(camera_id, captured_at);
"""

COLUMNS = ["camera_id", "camera_name", "source", "track_id", "vehicle_type", "plate_text", "raw_text",
           "ocr_conf", "status", "plate_check", "clear_frames", "plate_hint", "captured_at", "video_time",
           "vehicle_photo", "plate_photo", "scene_photo"]
NEW_COLUMNS = {"plate_check": "TEXT", "clear_frames": "INTEGER", "plate_hint": "REAL"}


def connect(path: Path = DB_FILE) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")  # several cameras (processes) can write at the same time
    old = {r[1] for r in con.execute("PRAGMA table_info(plate_reads)")}
    if old and "source" not in old:
        con.close()
        raise SystemExit(f"Old database layout in {path}. Delete it once and run again:\n"
                         f"    Remove-Item {path}")
    con.executescript(SCHEMA)
    for col, kind in NEW_COLUMNS.items():  # older DBs: add the new columns, keep the rows
        if old and col not in old:
            con.execute(f"ALTER TABLE plate_reads ADD COLUMN {col} {kind}")
    con.execute("CREATE INDEX IF NOT EXISTS idx_check ON plate_reads(plate_check)")
    con.commit()
    return con


def delete_camera_rows(con: sqlite3.Connection, camera_id: str) -> int:
    """Simulation reset: re-running a VIDEO FILE camera replaces its old rows. Never used for live cameras."""
    cur = con.execute("DELETE FROM plate_reads WHERE camera_id = ?", (camera_id,))
    con.commit()
    return cur.rowcount


def find_recent_plate(con: sqlite3.Connection, camera_id: str, plate_text: str, since: str):
    """Newest row of this camera with this plate captured at/after `since` ('YYYY-MM-DD HH:MM:SS'), or None.
    Used to join a vehicle that got a new track id to the row it already has."""
    return con.execute(
        "SELECT id, ocr_conf FROM plate_reads WHERE camera_id = ? AND plate_text = ? AND captured_at >= ? "
        "ORDER BY id DESC LIMIT 1", (camera_id, plate_text, since)).fetchone()


def update_read(con: sqlite3.Connection, row_id: int, row: dict) -> None:
    """Replace a row's values (same id) with a better read of the same vehicle."""
    cols = [c for c in COLUMNS if c in row]
    con.execute(f"UPDATE plate_reads SET {', '.join(c + ' = ?' for c in cols)} WHERE id = ?",
                [row[c] for c in cols] + [row_id])
    con.commit()


def insert_read(con: sqlite3.Connection, row: dict) -> int:
    cur = con.execute(
        f"INSERT INTO plate_reads ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
        [row.get(c) for c in COLUMNS],
    )
    con.commit()
    return cur.lastrowid
