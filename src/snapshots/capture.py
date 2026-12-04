"""Save a picture + one JSON log line when:
  - a person crosses a line IN or OUT    (camera snapshot.persons: true)
  - a chosen vehicle enters a zone        (camera snapshot.vehicles: true)

People (lines):
  - saved at the moment the line counter counts the crossing, so picture = count
  - pictures: <dir>/persons/in/ and <dir>/persons/out/    log: <dir>/persons.jsonl

Vehicles (zones):
  - "inside" = the centre of the box is inside the zone polygon (same as loitering)
  - each vehicle is saved ONCE per zone (per track ID), not on every frame
  - a colour target ("red car") is checked on every frame while the car is inside,
    so a car first seen half-hidden can still be saved once it is clearly visible
  - YOLO's guess flips between frames (car, car, truck, car...). So a vehicle is judged
    only after it was seen ``min_frames`` times, by the type YOLO said MOST OFTEN (a vote)
  - pictures: <dir>/vehicles/    log: <dir>/vehicles.jsonl
"""

import json
import logging
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from src.core.geometry import point_in_polygon
from src.core.types import CrossingEvent, Point, Track
from src.snapshots.color import vehicle_color
from src.snapshots.targets import Target

log = logging.getLogger(__name__)

MIN_FRAMES = 5  # see a thing this many times before deciding what it is
FORGET_AFTER_FRAMES = 300  # drop votes of tracks not seen for this long
_log_lock = threading.Lock()  # all cameras append to the same log files


@dataclass(frozen=True)
class SnapshotZone:
    zone_id: str
    polygon: list[Point]  # working-frame pixels
    targets: list[Target]


class SnapshotTaker:
    def __init__(
        self,
        camera_id: str,
        zones: list[SnapshotZone],
        out_dir: Path,
        video_url: str,
        timezone: str = "Asia/Kolkata",
        video_link: Callable[[float, int], dict] | None = None,  # (timestamp, frame index) -> extra log fields
        min_frames: int = MIN_FRAMES,
        lines: dict[str, set[str]] | None = None,  # line id -> {"in", "out"} to save
        camera_name: str = "",
    ):
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.lines = {k: set(v) for k, v in (lines or {}).items() if v}
        self.zones = [z for z in zones if z.targets]
        self.out_dir = Path(out_dir)
        self.video_url = video_url
        self.tz = ZoneInfo(timezone)
        self.video_link = video_link or (lambda ts, idx: {})
        self.min_frames = min_frames
        self._done: set[tuple[str, int]] = set()  # (zone, vehicle track id) already saved
        self._votes: dict[int, Counter] = {}  # vehicle track id -> class counts
        self._last_seen: dict[int, int] = {}
        self.saved = 0
        for sub in ("persons/in", "persons/out", "vehicles"):
            (self.out_dir / sub).mkdir(parents=True, exist_ok=True)

    def update(self, image: np.ndarray, timestamp: float, frame_index: int,
               tracks: list[Track]) -> list[dict]:
        """Check vehicle tracks against all zones. Returns new log records."""
        records = []
        decided = self._vote(tracks, frame_index)
        for z in self.zones:
            for t in decided:
                key = (z.zone_id, t.track_id)
                if key in self._done or not point_in_polygon((t.x, t.y), z.polygon):
                    continue
                target = self._match(image, t, z.targets)
                if target is None:
                    continue
                self._done.add(key)
                rec = self._save_zone(image, timestamp, frame_index, z.zone_id, t, target)
                if rec:
                    records.append(rec)
        return records

    def crossing(self, image: np.ndarray, frame_index: int, event: CrossingEvent,
                 track: Track | None) -> dict | None:
        """A person crossed a line (from the line counter). Save if that line wants it."""
        if event.direction not in self.lines.get(event.line_id, ()):
            return None
        d = event.direction
        return self._write(
            image, event.timestamp, frame_index,
            folder=f"persons/{d}",
            name=f"{self.camera_id}_{event.line_id}_{d}",
            track_id=event.track_id,
            box=track.box if track else None,
            label=f"{d.upper()} #{event.track_id} {event.line_id}",
            fields={"type": "line", "object": "person", "line": event.line_id, "direction": d},
        )

    def _vote(self, tracks: list[Track], frame_index: int) -> list[Track]:
        """Count each track's class every frame. Returns the tracks seen at least
        ``min_frames`` times, with cls set to the class seen most often."""
        out = []
        for t in tracks:
            key = t.track_id
            votes = self._votes.setdefault(key, Counter())
            votes[t.cls] += 1
            self._last_seen[key] = frame_index
            if sum(votes.values()) >= self.min_frames:
                out.append(replace(t, cls=votes.most_common(1)[0][0]))
        if frame_index % 100 == 0:
            for key in [k for k, seen in self._last_seen.items()
                        if frame_index - seen > FORGET_AFTER_FRAMES]:
                self._votes.pop(key, None)
                self._last_seen.pop(key, None)
        return out

    def _match(self, image: np.ndarray, t: Track, targets: list[Target]) -> Target | None:
        color = None
        checked = False
        for target in targets:
            if target.cls != t.cls:
                continue
            if target.color is None:
                return target
            if not checked:
                color, checked = vehicle_color(image, t.box), True
            if color == target.color:
                return target
        return None

    def _save_zone(self, image: np.ndarray, timestamp: float, frame_index: int, zone_id: str,
                   t: Track, target: Target) -> dict | None:
        return self._write(
            image, timestamp, frame_index,
            folder="vehicles",
            name=f"{self.camera_id}_{zone_id}_{target.label.replace(' ', '-')}",
            track_id=t.track_id,
            box=t.box,
            label=f"{target.label} #{t.track_id} {zone_id}",
            fields={"type": "zone", "zone": zone_id, "object": target.label},
        )

    def _write(self, image: np.ndarray, timestamp: float, frame_index: int, folder: str,
               name: str, track_id: int, box: tuple[int, int, int, int] | None, label: str,
               fields: dict) -> dict | None:
        """Save the picture (box + label drawn) and append one line to persons.jsonl
        or vehicles.jsonl (picked by the folder)."""
        log_name = "persons.jsonl" if folder.startswith("persons") else "vehicles.jsonl"
        when = datetime.fromtimestamp(timestamp, self.tz)
        path = self.out_dir / folder / f"{name}_{when:%Y%m%d-%H%M%S}_id{track_id}.jpg"

        pic = image.copy()
        if box is not None:
            x1, y1, x2, y2 = box
            cv2.rectangle(pic, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(pic, label, (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        try:
            if not cv2.imwrite(str(path), pic):
                raise OSError("cv2.imwrite returned False")
        except Exception:  # a full disk must never stop counting
            log.exception("snapshot: cannot save %s", path)
            return None

        rec = {
            "type": fields.pop("type"),
            "time": when.isoformat(timespec="seconds"),
            "camera": self.camera_id,
            "camera_name": self.camera_name,
            **fields,
            "track_id": track_id,
            "image": path.as_posix(),
            "video_url": self.video_url,
            **self.video_link(timestamp, frame_index),
        }
        try:
            with _log_lock, open(self.out_dir / log_name, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception:
            log.exception("snapshot: cannot write %s", log_name)
        self.saved += 1
        log.info("SNAPSHOT camera=%s %s -> %s", self.camera_id, label, path.name)
        return rec
