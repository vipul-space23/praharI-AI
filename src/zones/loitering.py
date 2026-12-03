"""Vehicle loitering in one zone. Pure logic: vehicle tracks in, warnings out.

Rules (all times in seconds):
  - a vehicle is "inside" when the centre of its box is inside the zone polygon
  - its timer starts the first time it is inside
  - after ``loiter_seconds`` inside -> one "start" warning event (once per vehicle stay)
  - short gaps do NOT reset the timer: if the vehicle is hidden (a bus drives in front)
    or briefly outside for up to ``grace_seconds``, the stay continues
  - the tracker sometimes gives a parked car a NEW ID after it was hidden. A new ID that
    appears within ``handover_px`` of a vehicle that vanished inside the zone takes over
    that vehicle's timer, so the stay is not restarted
  - after ``grace_seconds`` without being seen inside, the stay ends -> "end" event if it
    had warned (with how long it stayed)
"""

import logging
from dataclasses import dataclass
from typing import Literal

from src.core.geometry import point_in_polygon
from src.core.types import Point, Track

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoiterEvent:
    camera_id: str
    zone_id: str
    track_id: int
    cls: int  # vehicle class (see VEHICLE_CLASSES)
    kind: Literal["start", "end"]  # start = warning raised, end = vehicle left
    seconds: float  # how long it has been / was inside
    timestamp: float


@dataclass
class _Stay:
    since: float  # first time seen inside
    last_inside: float  # last time seen inside
    pos: Point
    cls: int
    warned: bool = False


class LoiterZone:
    def __init__(
        self,
        polygon: list[Point],
        zone_id: str = "Z1",
        camera_id: str = "cam",
        loiter_seconds: float = 20.0,
        grace_seconds: float = 3.0,
        handover_px: float = 60.0,
    ):
        if len(polygon) < 3:
            raise ValueError("a zone needs at least 3 corners")
        self.polygon = polygon
        self.zone_id = zone_id
        self.camera_id = camera_id
        self.loiter_seconds = loiter_seconds
        self.grace_seconds = grace_seconds
        self.handover_px = handover_px
        self.stays: dict[int, _Stay] = {}  # track id -> its current stay in this zone
        self.now = 0.0

    def update(self, vehicles: list[Track], timestamp: float) -> list[LoiterEvent]:
        self.now = timestamp
        events: list[LoiterEvent] = []
        seen: set[int] = set()

        for v in vehicles:
            p = (v.x, v.y)
            if not point_in_polygon(p, self.polygon):
                continue
            seen.add(v.track_id)
            stay = self.stays.get(v.track_id)
            if stay is None:
                stay = self._take_over(p, timestamp) or _Stay(timestamp, timestamp, p, v.cls)
                self.stays[v.track_id] = stay
            stay.last_inside, stay.pos = timestamp, p

        for tid, stay in list(self.stays.items()):
            seconds = stay.last_inside - stay.since
            if tid in seen and not stay.warned and seconds >= self.loiter_seconds:
                stay.warned = True
                events.append(self._event(tid, stay, "start", seconds))
            elif tid not in seen and timestamp - stay.last_inside > self.grace_seconds:
                del self.stays[tid]
                if stay.warned:
                    events.append(self._event(tid, stay, "end", seconds))
        return events

    def _take_over(self, p: Point, now: float) -> _Stay | None:
        """A vehicle that vanished nearby (not seen this frame) hands its stay to the new ID."""
        best, best_d = None, self.handover_px
        for tid, stay in self.stays.items():
            if stay.last_inside >= now:
                continue  # seen this frame: a different vehicle
            d = ((p[0] - stay.pos[0]) ** 2 + (p[1] - stay.pos[1]) ** 2) ** 0.5
            if d <= best_d:
                best, best_d = tid, d
        if best is None:
            return None
        log.debug("[%s/%s] vehicle %d timer handed to a new ID", self.camera_id, self.zone_id, best)
        return self.stays.pop(best)

    def _event(self, tid: int, stay: _Stay, kind: Literal["start", "end"], seconds: float) -> LoiterEvent:
        return LoiterEvent(self.camera_id, self.zone_id, tid, stay.cls, kind, seconds, self.now)

    # ---------- read-only views for drawing ----------

    def timers(self) -> dict[int, float]:
        """Seconds inside, for every vehicle in the zone right now."""
        return {tid: s.last_inside - s.since for tid, s in self.stays.items()
                if s.last_inside >= self.now}

    @property
    def vehicles_inside(self) -> int:
        return sum(1 for s in self.stays.values() if self.now - s.last_inside <= self.grace_seconds)

    @property
    def loitering(self) -> int:
        """Vehicles over the time limit (still counted while briefly hidden)."""
        return sum(1 for s in self.stays.values() if s.warned)

    @property
    def alarm(self) -> bool:
        return self.loitering > 0
