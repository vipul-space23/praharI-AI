"""Every folder the app uses, in one place. Works no matter which folder you start from.

    D:\\project                    ROOT
      config/cameras.yaml          CONFIG_FILE
      models/                      YOLO weights (path set in cameras.yaml)
      data/                        input test videos
        history_sheeters/          HISTORY_SHEETERS_DIR: photos of people not allowed
      cookies.txt                  optional YouTube login cookies
      storage/                     EVERYTHING the app writes (safe to delete)
        logs/                      LOGS_DIR
        snapshots/                 SNAPSHOTS_DIR
        output/                    OUTPUT_DIR (annotated videos, diagnose images)
        faces/                     FACES_DIR (faces.db, faces.jsonl, persons/, crops/)
          history_sheeter_alerts/  SHEETER_ALERTS_DIR (alert snapshots + alerts.jsonl)

Relative paths in cameras.yaml (data/demo.mp4, models/yolo11m.pt, storage/snapshots)
are relative to ROOT, never to the current folder.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CONFIG_FILE = ROOT / "config" / "cameras.yaml"
COOKIES_FILE = ROOT / "cookies.txt"

STORAGE_DIR = ROOT / "storage"
LOGS_DIR = STORAGE_DIR / "logs"
SNAPSHOTS_DIR = STORAGE_DIR / "snapshots"
OUTPUT_DIR = STORAGE_DIR / "output"
FACES_DIR = STORAGE_DIR / "faces"  # faces.db, faces.jsonl, persons/, crops/unsure/
# History-sheeters (people NOT allowed on campus). INPUT photos live in data/ (not storage/,
# which is safe to delete): drop photos here (later: uploaded from a UI).
HISTORY_SHEETERS_DIR = ROOT / "data" / "history_sheeters"
# OUTPUT: every time a history-sheeter is seen: frame snapshot + alerts.jsonl
SHEETER_ALERTS_DIR = FACES_DIR / "history_sheeter_alerts"


def from_root(path: str | Path) -> Path:
    """Absolute paths stay as they are; relative ones are taken from ROOT."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def is_file_source(source: str) -> bool:
    """A video file path (not rtsp://..., https://..., or a webcam number like '0')."""
    return "://" not in source and not source.isdigit()
