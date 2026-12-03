"""Person tracker (ByteTrack). Only this file imports the tracking library.

ByteTrack matches each person's WHOLE BODY BOX from frame to frame (how much the
boxes overlap), in two stages: strong boxes first, then weak (half-hidden) boxes,
so a person keeps the same ID when partly covered. That is why detector.conf is low
(~0.1): ByteTrack needs the weak boxes too.
"""

from typing import TYPE_CHECKING, Protocol

import numpy as np

from src.core.types import Detection, Track

if TYPE_CHECKING:
    from src.config import TrackerConfig


class Tracker(Protocol):
    def update(self, detections: list[Detection]) -> list[Track]: ...


class _Boxes:
    """The minimal 'results' object Ultralytics' BYTETracker reads: conf, cls, xywh, masks."""

    def __init__(self, conf: np.ndarray, xywh: np.ndarray, cls: np.ndarray | None = None):
        self.conf = conf
        self.xywh = xywh
        self.cls = np.zeros(len(conf), dtype=np.float32) if cls is None else cls

    @classmethod
    def from_detections(cls, detections: list[Detection]) -> "_Boxes":
        if not detections:
            return cls(np.zeros(0, np.float32), np.zeros((0, 4), np.float32))
        conf = np.array([d.conf for d in detections], dtype=np.float32)
        xywh = np.array(
            [((d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2, d.x2 - d.x1, d.y2 - d.y1) for d in detections],
            dtype=np.float32,
        )
        classes = np.array([d.cls for d in detections], dtype=np.float32)
        return cls(conf, xywh, classes)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask: np.ndarray) -> "_Boxes":
        return _Boxes(self.conf[mask], self.xywh[mask], self.cls[mask])


class ByteTrackTracker:
    """ByteTrack (Ultralytics implementation). IDs are per instance = per camera."""

    def __init__(
        self,
        track_high_thresh: float = 0.4,  # boxes above this are matched first
        track_low_thresh: float = 0.1,  # boxes between low and high are used to keep tracks alive
        new_track_thresh: float = 0.4,  # a new ID needs at least this confidence
        track_buffer: int = 30,  # frames a lost track is kept
        match_thresh: float = 0.8,  # IoU matching cost limit
        fuse_score: bool = True,
        count_point: str = "center",  # "center" = middle of the box, "bottom" = feet
    ):
        from types import SimpleNamespace

        from ultralytics.trackers.byte_tracker import BYTETracker

        args = SimpleNamespace(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            track_buffer=track_buffer,
            match_thresh=match_thresh,
            fuse_score=fuse_score,
        )
        self.tracker = BYTETracker(args)
        if count_point not in ("center", "bottom"):
            raise ValueError(f"count_point must be 'center' or 'bottom', got {count_point!r}")
        self.count_point = count_point

    def update(self, detections: list[Detection]) -> list[Track]:
        out = self.tracker.update(_Boxes.from_detections(detections))
        tracks: list[Track] = []
        for row in out:  # [x1, y1, x2, y2, track_id, score, cls, idx]
            x1, y1, x2, y2, tid = (float(v) for v in row[:5])
            # whole box is kept for drawing; (x, y) = count point (box centre or feet)
            y = y2 if self.count_point == "bottom" else (y1 + y2) / 2
            tracks.append(Track(int(tid), (x1 + x2) / 2, y,
                                (int(x1), int(y1), int(x2), int(y2)), int(row[6])))
        return tracks


def make_tracker(cfg: "TrackerConfig", count_point: str = "center") -> Tracker:
    return ByteTrackTracker(**cfg.model_dump(), count_point=count_point)
