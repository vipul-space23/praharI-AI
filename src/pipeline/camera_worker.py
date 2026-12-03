"""One camera = one worker: source -> detector -> trackers -> lines + zones -> events.

  people   -> person tracker  -> motion check -> line counters (IN / OUT)
  vehicles -> vehicle tracker -> zones (loitering warnings)   [only if the camera has zones]

Each worker owns its own detector, trackers and counters, so cameras never share
state and can run in parallel threads.
"""

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.config import AppConfig, CameraConfig
from src.core.line_counter import LineCrossingCounter
from src.core.motion import MotionFilter
from src.core.types import CrossingEvent, EventHandler, Track
from src.paths import from_root
from src.pipeline import overlay
from src.snapshots.capture import SnapshotTaker, SnapshotZone
from src.snapshots.targets import parse_target
from src.sources.video_source import Frame, SourceError, VideoSource, redact, youtube_time_url
from src.vision.detector import PERSON_CLASS, VEHICLE_CLASSES, Detector
from src.vision.tracker import Tracker
from src.zones import draw as zone_draw
from src.zones.loitering import LoiterEvent, LoiterZone

log = logging.getLogger(__name__)

RESTART_DELAY_S = 5.0
FLASH_FRAMES = 8


@dataclass
class FrameResult:
    frame: Frame
    tracks: list[Track]  # people
    events: list[CrossingEvent]
    loiter_events: list[LoiterEvent] = field(default_factory=list)
    moving_ids: set[int] = field(default_factory=set)  # people that passed the motion check
    vehicles: list[Track] = field(default_factory=list)
    snapshots: list[dict] = field(default_factory=list)  # log records saved this frame


def log_event(e: CrossingEvent) -> None:
    log.info("EVENT camera=%s line=%s track=%d %s", e.camera_id, e.line_id, e.track_id,
             e.direction.upper())


def log_loiter_event(e: LoiterEvent) -> None:
    kind = VEHICLE_CLASSES.get(e.cls, "vehicle")
    if e.kind == "start":
        log.warning("WARNING %s  camera=%s  %s %d loitering %.0fs", e.zone_id, e.camera_id,
                    kind, e.track_id, e.seconds)
    else:
        log.info("LOITER END %s  camera=%s  %s %d left after %.0fs", e.zone_id, e.camera_id,
                 kind, e.track_id, e.seconds)


class CameraWorker:
    def __init__(
        self,
        camera: CameraConfig,
        cfg: AppConfig,
        on_event: EventHandler = log_event,
        detector: Detector | None = None,
        tracker: Tracker | None = None,
        source: VideoSource | None = None,
        render: bool = True,
        save_path: Path | None = None,
        vehicle_tracker: Tracker | None = None,
    ):
        self.camera = camera
        self.cfg = cfg
        self.on_event = on_event
        self.render = render
        self.save_path = save_path
        self.source = source or VideoSource(camera.resolved_source, max_width=cfg.max_width,
                                             frame_stride=camera.frame_stride)
        self.watch_vehicles = bool(camera.zones)  # vehicles are only needed for zones
        self.detector = detector or _make_detector(cfg, self.watch_vehicles)
        # people: dot at centre or feet (counting.count_point); vehicles always use the centre
        self.tracker = tracker or _make_tracker(cfg, cfg.counting_for(camera).count_point)
        # separate tracker so vehicle IDs never mix with people IDs
        self.vehicle_tracker = vehicle_tracker or (_make_tracker(cfg) if self.watch_vehicles else None)
        self.counters: list[LineCrossingCounter] = []
        self.zones: list[LoiterZone] = []
        self.snapshots: SnapshotTaker | None = None
        self.motion = MotionFilter(cfg.counting_for(camera).min_move_px)
        # snapshots only take vehicles that moved (a red post box YOLO calls "car" never moves)
        self.vehicle_motion = MotionFilter(cfg.counting_for(camera).min_move_px)
        self._built = False
        self.frames_processed = 0
        self.fps = 0.0
        self._flash_until = 0
        self._latest: np.ndarray | None = None
        self._lock = threading.Lock()
        self._writer: cv2.VideoWriter | None = None

    @property
    def id(self) -> str:
        return self.camera.id

    # ---------- per-frame work (also used directly by diagnose) ----------

    def process(self, frame: Frame) -> FrameResult:
        if not self._built:
            h, w = frame.image.shape[:2]
            self.counters = self._build_counters(w, h)
            self.zones = self._build_zones(w, h)
            self.snapshots = self._build_snapshots(w, h)
            if not self.counters and not self.zones:
                log.warning("camera %s has no lines and no zones: nothing will be counted", self.id)
            self._built = True

        detections = self.detector.detect(frame.image)
        people = [d for d in detections if d.cls == PERSON_CLASS]

        tracks = self.tracker.update(people)
        moving_ids = self.motion.update(tracks, frame.index)
        events: list[CrossingEvent] = []
        for c in self.counters:
            events.extend(c.update(tracks, frame.index, frame.timestamp, moving_ids))
        for e in events:
            self._emit(e)
        snaps: list[dict] = []
        if self.snapshots is not None and events:
            by_id = {t.track_id: t for t in tracks}
            for e in events:
                rec = self.snapshots.crossing(frame.image, frame.index, e, by_id.get(e.track_id))
                if rec:
                    snaps.append(rec)

        vehicles: list[Track] = []
        loiter_events: list[LoiterEvent] = []
        if self.vehicle_tracker is not None:
            vehicles = self.vehicle_tracker.update(
                [d for d in detections if d.cls in VEHICLE_CLASSES])
            now = self._zone_clock(frame)
            for z in self.zones:
                loiter_events.extend(z.update(vehicles, now))
            for le in loiter_events:
                log_loiter_event(le)
        if self.snapshots is not None and self.snapshots.zones:
            moving_vehicles = self.vehicle_motion.update(vehicles, frame.index)
            movers = [v for v in vehicles if v.track_id in moving_vehicles]
            snaps += self.snapshots.update(frame.image, frame.timestamp, frame.index, movers)
        self.frames_processed += 1
        return FrameResult(frame, tracks, events, loiter_events, moving_ids, vehicles, snaps)

    def _zone_clock(self, frame: Frame) -> float:
        """Seconds for loiter timers. Live: real time. File: video time, so a file
        processed slower or faster than real time still gives correct seconds."""
        if self.source.live:
            return frame.timestamp
        return frame.index * self.camera.frame_stride / (self.source.fps or 25.0)

    def _build_counters(self, w: int, h: int) -> list[LineCrossingCounter]:
        counting = self.cfg.counting_for(self.camera)

        def px(p: tuple[float, float]) -> tuple[float, float]:
            return (p[0] * w, p[1] * h)

        counters = [
            LineCrossingCounter(
                px(ln.a), px(ln.b), px(ln.in_point),
                role=ln.role,
                min_distance_px=counting.min_distance_px,
                cooldown_frames=counting.cooldown_frames,
                line_id=ln.id,
                camera_id=self.camera.id,
            )
            for ln in self.camera.lines
        ]
        log.info("camera %s: working size %dx%d, lines %s",
                 self.id, w, h, [c.line_id for c in counters])
        return counters

    def _build_zones(self, w: int, h: int) -> list[LoiterZone]:
        zones = [
            LoiterZone(
                [(x * w, y * h) for x, y in z.points],
                zone_id=z.id,
                camera_id=self.camera.id,
                loiter_seconds=z.loiter_seconds,
                grace_seconds=z.grace_seconds,
            )
            for z in self.camera.zones
        ]
        if zones:
            log.info("camera %s: loitering zones %s", self.id,
                     [f"{z.zone_id} ({z.loiter_seconds:g}s)" for z in zones])
        return zones

    def line_snapshot(self, line) -> set[str]:
        """Which crossings of this line to save. Camera switch persons: false = none.
        Line without its own setting = IN + OUT."""
        if not self.camera.snapshot.persons:
            return set()
        return {"in", "out"} if line.snapshot is None else set(line.snapshot)

    def _build_snapshots(self, w: int, h: int) -> SnapshotTaker | None:
        zones = [
            SnapshotZone(z.id, [(x * w, y * h) for x, y in z.points],
                         [parse_target(t) for t in z.snapshot])
            for z in self.camera.zones if z.snapshot
        ] if self.camera.snapshot.vehicles else []
        lines = {ln.id: want for ln in self.camera.lines if (want := self.line_snapshot(ln))}
        if not zones and not lines:
            return None
        log.info("camera %s: snapshots zones=%s lines=%s", self.id,
                 {z.zone_id: [t.label for t in z.targets] for z in zones},
                 {k: sorted(v) for k, v in lines.items()})
        # video_url = source as written in cameras.yaml (${ENV} passwords stay hidden)
        return SnapshotTaker(self.id, zones, self.cfg.snapshot_path,
                             redact(self.camera.source), self.cfg.site.timezone,
                             self._video_link, lines=lines, camera_name=self.camera.name)

    def _video_link(self, timestamp: float, frame_index: int) -> dict:
        """Where in the video this moment is: a YouTube link with &t=, or the file position."""
        if self.source.live:
            yt = getattr(self.source, "youtube", None)
            if yt is None:
                return {}
            return {"video_time_url": youtube_time_url(yt.video_id, yt.started_at, timestamp)}
        secs = int(frame_index * self.camera.frame_stride / (self.source.fps or 25.0))
        return {"video_time": f"{secs // 3600:02d}:{secs // 60 % 60:02d}:{secs % 60:02d}",
                "video_seconds": secs}

    def _emit(self, event: CrossingEvent) -> None:
        try:
            self.on_event(event)
        except Exception:  # a bad handler must never stop counting
            log.exception("event handler failed for %s", event)

    # ---------- thread loop ----------

    def run(self, stop: threading.Event) -> None:
        """Process frames until the file ends or ``stop`` is set.

        Live cameras restart after an unexpected error; files stop.
        """
        while not stop.is_set():
            try:
                self._loop(stop)
                if not self.source.live:
                    break
            except SourceError as exc:
                log.error("camera %s: %s", self.id, exc)
                if not self.source.live:
                    break
            except Exception:
                log.exception("camera %s crashed", self.id)
                if not self.source.live:
                    break
            if not stop.is_set():
                log.info("camera %s: restarting in %.0fs", self.id, RESTART_DELAY_S)
                stop.wait(RESTART_DELAY_S)
        self._close_writer()
        log.info("camera %s stopped. %s", self.id, self.summary())

    def _loop(self, stop: threading.Event) -> None:
        t0, n0 = time.monotonic(), self.frames_processed
        for frame in self.source.frames(stop):
            result = self.process(frame)
            now = time.monotonic()
            if now - t0 >= 2.0:
                self.fps = (self.frames_processed - n0) / (now - t0)
                t0, n0 = now, self.frames_processed
            if self.render or self.save_path:
                self._render(result)

    def _render(self, r: FrameResult) -> None:
        img = r.frame.image.copy()
        if r.events:
            self._flash_until = r.frame.index + FLASH_FRAMES
        flash = r.frame.index < self._flash_until
        for i, z in enumerate(self.zones):
            zone_draw.draw_zone(img, z, i)
        zone_draw.draw_vehicles(img, r.vehicles, self.zones)
        for c in self.counters:
            overlay.draw_line(img, c, flash)
        overlay.draw_tracks(img, r.tracks, r.moving_ids)
        bottom = overlay.draw_counts(img, self.id, self.counters, self.fps)
        zone_draw.draw_zone_panel(img, self.zones, top=bottom)
        zone_draw.draw_warning_banner(img, self.zones)

        if self.save_path:
            if self._writer is None:
                self.save_path.parent.mkdir(parents=True, exist_ok=True)
                h, w = img.shape[:2]
                self._writer = cv2.VideoWriter(str(self.save_path),
                                               cv2.VideoWriter_fourcc(*"mp4v"),
                                               self.source.fps or 25.0, (w, h))
            self._writer.write(img)
        with self._lock:
            self._latest = img

    def _close_writer(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            log.info("camera %s: saved %s", self.id, self.save_path)

    # ---------- read-only views for the runner ----------

    def latest_frame(self) -> np.ndarray | None:
        with self._lock:
            return self._latest

    def totals(self) -> tuple[int, int, int]:
        total_in = sum(c.count_in for c in self.counters)
        total_out = sum(c.count_out for c in self.counters)
        return total_in, total_out, max(0, total_in - total_out)

    def summary(self) -> str:
        i, o, inside = self.totals()
        text = (f"IN={i} OUT={o} INSIDE={inside} frames={self.frames_processed} "
                f"fps={self.fps:.1f} connected={self.source.connected}")
        for c in self.counters:
            text += f" | {c.line_id}: in={c.count_in} out={c.count_out}"
        for z in self.zones:
            text += f" | {z.zone_id}: vehicles={z.vehicles_inside} loitering={z.loitering}"
        return text


def _make_detector(cfg: AppConfig, with_vehicles: bool = False) -> Detector:
    from src.vision.detector import YoloDetector  # heavy import, only when needed

    d = cfg.detector
    classes = [PERSON_CLASS] + (list(VEHICLE_CLASSES) if with_vehicles else [])
    return YoloDetector(str(from_root(d.model)), conf=d.conf, imgsz=d.imgsz, device=d.device,
                        classes=classes)


def _make_tracker(cfg: AppConfig, count_point: str = "center") -> Tracker:
    from src.vision.tracker import make_tracker

    return make_tracker(cfg.tracker, count_point)
