"""App configuration: config/cameras.yaml -> validated pydantic models.

A camera ``source`` is either a video file path or a live URL (rtsp://...).
Use ${ENV_VAR} in the source to keep passwords out of the file, e.g.
    source: rtsp://${CAM1_USER}:${CAM1_PASS}@192.168.1.20:554/stream1
"""

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.paths import CONFIG_FILE, from_root, is_file_source

DEFAULT_CONFIG_PATH = CONFIG_FILE  # absolute: works from any folder

NormPoint = tuple[float, float]  # 0..1 of frame width / height


class _Strict(BaseModel):
    """Unknown keys are an error, so a typo in cameras.yaml is never silently ignored."""

    model_config = ConfigDict(extra="forbid")


class LineConfig(_Strict):
    id: str = "E1"
    a: NormPoint
    b: NormPoint
    in_point: NormPoint  # any point on the IN side of the line
    role: Literal["both", "entry_only", "exit_only"] = "both"
    counts_toward_total: bool = True  # False for inside lines (between areas), not the door
    # which crossings of this line get a picture (only when the camera has snapshot.persons: true):
    # [in, out], [in], [out], or [] = this line off. Not set = IN + OUT.
    snapshot: list[Literal["in", "out"]] | None = None

    @field_validator("a", "b", "in_point")
    @classmethod
    def _normalised(cls, p: NormPoint) -> NormPoint:
        if not all(0.0 <= v <= 1.0 for v in p):
            raise ValueError(f"point {p} must be 0..1 (fraction of frame size)")
        return p


class ZoneConfig(_Strict):
    """Vehicle loitering zone (see src/zones/)."""

    id: str = "Z1"
    points: list[NormPoint] = Field(min_length=3)  # polygon corners, in order
    loiter_seconds: float = Field(default=20.0, gt=0)  # vehicle inside longer than this -> WARNING
    grace_seconds: float = Field(default=3.0, ge=0)  # hidden / outside this long before its timer resets
    # take a picture when one of these enters the zone (only when the camera has
    # snapshot.vehicles: true), e.g. [truck, bus, red car, blue car]
    snapshot: list[str] = []

    @field_validator("snapshot")
    @classmethod
    def _known_targets(cls, targets: list[str]) -> list[str]:
        from src.snapshots.targets import parse_target

        for t in targets:
            parse_target(t)  # raises ValueError if unknown
        return targets

    @field_validator("points")
    @classmethod
    def _normalised(cls, pts: list[NormPoint]) -> list[NormPoint]:
        for p in pts:
            if not all(0.0 <= v <= 1.0 for v in p):
                raise ValueError(f"point {p} must be 0..1 (fraction of frame size)")
        return pts


class CountingConfig(_Strict):
    min_distance_px: float = 8.0  # count point must be this far from the line to count a side
    cooldown_frames: int = 10  # same track cannot fire twice within this many frames
    # a track counts only after its centre moved this far from where it was first seen
    # (still objects like posters / poles never count). 0 = off
    min_move_px: float = Field(default=30.0, ge=0)
    # where the person's dot sits on the box: center = middle of the body,
    # bottom = feet (bottom middle). Used for line crossing, moving check and the dot drawn.
    count_point: Literal["center", "bottom"] = "center"


class DetectorConfig(_Strict):
    model: str = "models/yolov8n.pt"
    conf: float = 0.1  # low on purpose: ByteTrack uses weak boxes to keep IDs alive
    imgsz: int = 1280
    device: str | None = None  # None = auto, "cpu", "0" = first GPU


class TrackerConfig(_Strict):
    """ByteTrack settings (the only tracker)."""

    track_high_thresh: float = 0.4  # boxes above this are matched first
    track_low_thresh: float = 0.1  # weaker boxes (half-hidden people) only keep existing IDs alive
    new_track_thresh: float = 0.4  # a new ID needs at least this confidence
    track_buffer: int = 30  # frames a lost person is remembered (same ID if they come back)
    match_thresh: float = 0.8  # how loosely boxes may overlap to count as the same person
    fuse_score: bool = True


class SiteConfig(_Strict):
    id: str = Field(default="site1", min_length=1)
    timezone: str = "Asia/Kolkata"  # a counting day runs midnight to midnight here

    @field_validator("timezone")
    @classmethod
    def _known_timezone(cls, tz: str) -> str:
        from zoneinfo import ZoneInfo

        ZoneInfo(tz)  # raises if unknown
        return tz


class RedisConfig(_Strict):
    url: str = "redis://127.0.0.1:6379/0"
    stream: str = "pc:events"  # crossing events go here
    group: str = "counter"  # consumer group of the counting service
    stream_maxlen: int = 100_000  # stream is trimmed to about this many events
    keep_days: int = 35  # daily counts are kept this long


class SnapshotSwitch(_Strict):
    """Pictures for one camera. Both OFF unless switched on in cameras.yaml."""

    persons: bool = False  # people crossing lines IN / OUT -> snapshots/persons/, persons.jsonl
    vehicles: bool = False  # vehicles entering zones -> snapshots/vehicles/, vehicles.jsonl


class CameraConfig(_Strict):
    id: str = Field(min_length=1)
    name: str = ""
    source: str = Field(min_length=1)
    enabled: bool = True
    frame_stride: int = Field(default=1, ge=1)  # process every Nth frame (2 = half the frames)
    snapshot: SnapshotSwitch = SnapshotSwitch()
    lines: list[LineConfig] = []
    zones: list[ZoneConfig] = []
    counting: CountingConfig | None = None  # None = use the global counting settings

    @property
    def resolved_source(self) -> str:
        """${ENV} filled in; a relative video file path is taken from the project root."""
        src = os.path.expandvars(self.source)
        return str(from_root(src)) if is_file_source(src) else src

    @model_validator(mode="after")
    def _unique_line_ids(self) -> "CameraConfig":
        ids = [ln.id for ln in self.lines]
        if len(ids) != len(set(ids)):
            raise ValueError(f"camera {self.id}: duplicate line ids {ids}")
        zone_ids = [z.id for z in self.zones]
        if len(zone_ids) != len(set(zone_ids)):
            raise ValueError(f"camera {self.id}: duplicate zone ids {zone_ids}")
        return self


class AppConfig(_Strict):
    max_width: int = 1280  # frames are shrunk to this width before detection
    snapshot_dir: str = "storage/snapshots"  # pictures + persons.jsonl / vehicles.jsonl go here
    detector: DetectorConfig = DetectorConfig()
    tracker: TrackerConfig = TrackerConfig()
    counting: CountingConfig = CountingConfig()
    site: SiteConfig = SiteConfig()
    redis: RedisConfig = RedisConfig()
    cameras: list[CameraConfig]

    @model_validator(mode="after")
    def _unique_camera_ids(self) -> "AppConfig":
        ids = [c.id for c in self.cameras]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate camera ids {ids}")
        return self

    def camera(self, camera_id: str) -> CameraConfig:
        for c in self.cameras:
            if c.id == camera_id:
                return c
        raise KeyError(f"camera '{camera_id}' not in config. Known: {[c.id for c in self.cameras]}")

    @property
    def snapshot_path(self) -> Path:
        return from_root(self.snapshot_dir)

    def counting_for(self, camera: CameraConfig) -> CountingConfig:
        return camera.counting or self.counting

    @property
    def enabled_cameras(self) -> list[CameraConfig]:
        return [c for c in self.cameras if c.enabled]


def load_raw(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    return AppConfig(**load_raw(path))


# Written at the top of cameras.yaml on every save (saving drops all other comments).
CONFIG_HELP = """\
# ============================================================================
# SNAPSHOTS (picture + JSON log line). New cameras: OFF.
#
# 1) Switch on per camera:
#      snapshot:
#        persons: true    # people crossing lines IN/OUT -> snapshots/persons/in|out/
#                         #                                 snapshots/persons.jsonl
#        vehicles: true   # vehicles entering zones      -> snapshots/vehicles/
#                         #                                 snapshots/vehicles.jsonl
#
# 2) Pick lines (only used when persons: true). Under a line:
#      snapshot: [in, out]   IN and OUT   (same as no snapshot line)
#      snapshot: [in]        only IN
#      snapshot: [out]       only OUT
#      snapshot: []          this line OFF
#
# 3) Pick what a zone catches (only used when vehicles: true). Under a zone:
#      snapshot: [truck, bus, car, motorbike, red car, blue car]
#
# PERSON DOT (under counting:, global or per camera):
#      count_point: center   dot at the middle of the body
#      count_point: bottom   dot at the feet (bottom middle of the box)
#
# Restart run_count after changing this file.
# ============================================================================
"""


def write_config(raw: dict[str, Any], path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Validate, then write cameras.yaml with the help text on top."""
    AppConfig(**raw)  # never write a broken file
    path.write_text(CONFIG_HELP + yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


def save_shapes(camera_id: str, lines: list[LineConfig], zones: list[ZoneConfig],
                path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Replace ALL lines and zones of one camera, keeping the rest of the file's values."""
    raw = load_raw(path)
    cams = raw.get("cameras", [])
    cam = next((c for c in cams if c.get("id") == camera_id), None)
    if cam is None:
        raise KeyError(f"camera '{camera_id}' not in {path}")
    # exclude_none: a line without its own snapshot setting gets none written (= IN + OUT)
    cam["lines"] = [ln.model_dump(mode="json", exclude_none=True) for ln in lines]
    cam["zones"] = [z.model_dump(mode="json") for z in zones]
    write_config(raw, path)
