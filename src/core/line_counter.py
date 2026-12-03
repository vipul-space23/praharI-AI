"""Counts people crossing one line. Pure logic: tracks in, events out."""

import logging
import time
from typing import Literal

from src.core.geometry import distance_to_line, projection_t, side_of_line
from src.core.types import CrossingEvent, Direction, Point, Track

log = logging.getLogger(__name__)

Role = Literal["both", "entry_only", "exit_only"]


class LineCrossingCounter:
    """Per-track state. Counts a crossing when a track's count point (box centre) changes side of the line.

    Rules:
      - points beyond the ends of the segment are ignored
      - points closer than ``min_distance_px`` to the line are ignored (jitter band)
      - the same track cannot fire twice within ``cooldown_frames``
      - track state not seen for ``forget_after_frames`` is dropped (keeps memory
        flat on a 24/7 live stream)
    """

    def __init__(
        self,
        a: Point,
        b: Point,
        in_point: Point,
        role: Role = "both",
        min_distance_px: float = 20.0,
        cooldown_frames: int = 10,
        line_id: str = "E1",
        camera_id: str = "cam",
        forget_after_frames: int = 300,
    ):
        self.a, self.b = a, b
        self.in_sign = 1 if side_of_line(in_point, a, b) > 0 else -1
        self.role = role
        self.min_distance_px = min_distance_px
        self.cooldown_frames = cooldown_frames
        self.line_id = line_id
        self.camera_id = camera_id
        self.forget_after_frames = forget_after_frames

        self.last_side: dict[int, int] = {}
        self.last_event_frame: dict[int, int] = {}
        self.last_seen_frame: dict[int, int] = {}
        self.count_in = 0
        self.count_out = 0

    def update(
        self, tracks: list[Track], frame_no: int, timestamp: float | None = None,
        moving_ids: set[int] | None = None,
    ) -> list[CrossingEvent]:
        """``moving_ids``: only these tracks may count (None = all). Still tracks
        still have their side remembered, so a person who starts walking near the
        line is not missed."""
        ts = time.time() if timestamp is None else timestamp
        events: list[CrossingEvent] = []
        for t in tracks:
            self.last_seen_frame[t.track_id] = frame_no
            moving = moving_ids is None or t.track_id in moving_ids
            event = self._check(t, frame_no, ts, moving)
            if event is not None:
                events.append(event)

        if frame_no % 100 == 0:
            self._forget_old(frame_no)
        return events

    def _check(self, t: Track, frame_no: int, ts: float, moving: bool = True) -> CrossingEvent | None:
        p = (t.x, t.y)
        if not 0.0 <= projection_t(p, self.a, self.b) <= 1.0:
            return None  # walking past the end of the line
        if distance_to_line(p, self.a, self.b) < self.min_distance_px:
            return None  # too close to the line to trust the side

        side = 1 if side_of_line(p, self.a, self.b) > 0 else -1
        prev = self.last_side.get(t.track_id)
        self.last_side[t.track_id] = side
        if prev is None or prev == side:
            return None  # first sighting, or still on the same side
        if not moving:
            log.debug("[%s/%s] track %d ignored: not moving", self.camera_id, self.line_id, t.track_id)
            return None

        last = self.last_event_frame.get(t.track_id, -(10**9))
        if frame_no - last < self.cooldown_frames:
            log.debug("[%s/%s] track %d ignored: cooldown", self.camera_id, self.line_id, t.track_id)
            return None

        direction: Direction = "in" if side == self.in_sign else "out"
        if (self.role == "entry_only" and direction == "out") or (
            self.role == "exit_only" and direction == "in"
        ):
            log.debug("[%s/%s] track %d ignored: %s on %s line",
                      self.camera_id, self.line_id, t.track_id, direction, self.role)
            return None

        self.last_event_frame[t.track_id] = frame_no
        if direction == "in":
            self.count_in += 1
        else:
            self.count_out += 1
        return CrossingEvent(self.camera_id, self.line_id, t.track_id, direction, frame_no, ts)

    def _forget_old(self, frame_no: int) -> None:
        stale = [tid for tid, seen in self.last_seen_frame.items()
                 if frame_no - seen > self.forget_after_frames]
        for tid in stale:
            self.last_seen_frame.pop(tid, None)
            self.last_side.pop(tid, None)
            self.last_event_frame.pop(tid, None)

    @property
    def inside(self) -> int:
        return max(0, self.count_in - self.count_out)  # never below 0
