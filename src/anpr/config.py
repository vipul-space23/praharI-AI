"""Read config/anpr.yaml (ANPR cameras + settings). Separate from cameras.yaml.

Example:
    cfg = load_anpr_config()
    cam = cfg.camera("cam1")      # -> AnprCamera(id='cam1', source='data/ANPR.mp4', enabled=True, ...)
    cfg.enabled_cameras           # only cameras with enabled: true
"""

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.paths import ROOT, from_root, is_file_source

ANPR_CONFIG_FILE = ROOT / "config" / "anpr.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a typo in the YAML is an error, never ignored


class NoPlateAlarm(_Strict):
    """Warn only when the camera had a CLEAR view of a vehicle and still saw no plate.
    A frame is 'clear' when the vehicle is close, sharp, not blocked, not cut by the frame edge, and
    seen from the front/back (not the side). Blurry / hidden / far frames never count -> no false alarm."""
    enabled: bool = True
    min_width: int = Field(default=250, ge=1)            # px: vehicle must be at least this wide (close)
    min_sharpness: float = Field(default=60.0, ge=0)     # Laplacian variance of the vehicle photo (blur -> low)
    max_overlap: float = Field(default=0.10, ge=0, le=1) # part of the vehicle covered by another vehicle box
    edge_margin: int = Field(default=5, ge=0)            # px: vehicle touching the frame edge = cut off
    max_aspect: dict[str, float] = {"car": 1.8, "bus": 1.8, "truck": 1.8, "motorcycle": 1.0}  # w/h; wider = side view
    clear_frames: int = Field(default=6, ge=1)           # clear frames with no plate needed before the warning
    max_hint: float = Field(default=0.15, ge=0, lt=1)    # any plate-like box scoring above this = plate probably there
    banner_seconds: float = Field(default=4.0, ge=0)     # warning stays on screen this long after the vehicle leaves


class Relink(_Strict):
    """Give a vehicle its OLD id back when the tracker loses it for a moment and calls it new.
    A new id is joined to a vehicle lost in the last track_end_seconds when it appears where that vehicle
    was heading, has about the same size, the same type group (car/truck/bus or motorcycle) and the same colours."""
    enabled: bool = True
    max_distance: float = Field(default=1.0, gt=0)          # centre distance, in vehicle widths
    max_size_ratio: float = Field(default=1.6, ge=1)        # bigger/smaller width allowed
    min_similarity: float = Field(default=0.5, ge=-1, le=1) # colour histogram correlation (1 = same look)


class Sheeters(_Strict):
    """Vehicle History Sheeters: red alert when a WANTED plate (list in data/history_sheeters_vehicles) is seen."""
    enabled: bool = True
    confirm_reads: int = Field(default=2, ge=1)          # reads matching the same wanted plate before the alert
    near_min_length: int = Field(default=6, ge=1)        # 1-character-off matches only for reads this long
    reload_seconds: float = Field(default=30.0, gt=0)    # re-read the wanted list from the DB this often
    realert_seconds: float = Field(default=60.0, ge=0)   # same plate, same camera, new track id within this = no 2nd alert
    banner_seconds: float = Field(default=6.0, ge=0)     # red banner stays this long after the vehicle leaves


class AnprSettings(_Strict):
    vehicle_model: str = "models/yolo11m.pt"
    plate_model: str = "models/plate_yolo11s.pt"
    vehicle_conf: float = Field(default=0.4, gt=0, lt=1)
    plate_conf: float = Field(default=0.4, gt=0, lt=1)
    min_vehicle_width: int = Field(default=80, ge=1)
    min_frames: int = Field(default=8, ge=1)
    track_end_seconds: float = Field(default=2.0, gt=0)
    top_plates: int = Field(default=3, ge=1)
    max_width: int = Field(default=1920, ge=320)  # bigger frames are shrunk; plates need pixels

    # --- reading the plate on many frames (best read kept, like Frigate) ---
    recognition_threshold: float = Field(default=0.6, ge=0, le=1)  # OCR confidence below this = read thrown away
    min_plate_length: int = Field(default=6, ge=1)                  # shorter reads = junk, thrown away
    ocr_every_frames: int = Field(default=3, ge=1)                  # OCR a vehicle's plate at most every N frames
    ocr_max_reads: int = Field(default=12, ge=1)                    # OCR tries per vehicle (keeps it fast)
    merge_same_plate_seconds: float = Field(default=30.0, ge=0)     # same plate again within this = same car, 1 row

    # --- tracking (keep the same id for the same vehicle) ---
    tracker: str = "config/trackers/anpr_botsort.yaml"  # falls back to anpr_bytetrack.yaml if it can't load
    track_low_conf: float = Field(default=0.1, gt=0, lt=1)  # weak boxes still keep an EXISTING id alive
    relink: Relink = Relink()

    no_plate_alarm: NoPlateAlarm = NoPlateAlarm()
    sheeters: Sheeters = Sheeters()


class AnprCamera(_Strict):
    id: str = Field(min_length=1)
    name: str = ""
    source: str = Field(min_length=1)
    enabled: bool = False  # OFF unless switched on
    frame_stride: int = Field(default=1, ge=1)  # 2 = every 2nd frame

    @property
    def resolved_source(self) -> str:
        """${ENV} filled in (passwords stay out of the file); relative file path -> from project root."""
        src = os.path.expandvars(self.source)
        return str(from_root(src)) if is_file_source(src) else src

    @property
    def is_file(self) -> bool:
        return is_file_source(self.source)


class AnprConfig(_Strict):
    settings: AnprSettings = AnprSettings()
    cameras: list[AnprCamera] = []

    @model_validator(mode="after")
    def _unique_ids(self) -> "AnprConfig":
        ids = [c.id for c in self.cameras]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate camera ids in anpr.yaml: {ids}")
        return self

    @property
    def enabled_cameras(self) -> list[AnprCamera]:
        return [c for c in self.cameras if c.enabled]

    def camera(self, camera_id: str) -> AnprCamera:
        for c in self.cameras:
            if c.id == camera_id:
                return c
        raise KeyError(f"camera '{camera_id}' not in anpr.yaml. Cameras: {[c.id for c in self.cameras]}")


def load_anpr_config(path: Path = ANPR_CONFIG_FILE) -> AnprConfig:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    return AnprConfig(**(yaml.safe_load(path.read_text(encoding="utf-8")) or {}))
