"""Step 1 of ANPR: find vehicles (YOLO11) and give each one an id (ByteTrack).

Example:
    det = VehicleDetector("models/yolo11m.pt")
    for v in det.track(frame):
        print(v.track_id, v.kind, v.conf, v.box)   # 12 car 0.87 (410, 220, 690, 480)
""" 

from dataclasses import dataclass

import cv2
import numpy as np
from ultralytics import YOLO

from src.paths import ROOT

# COCO class number -> name. Only these 4 are vehicles.
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass
class Vehicle:
    track_id: int
    kind: str  # car / motorcycle / bus / truck
    conf: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels

    @property
    def width(self) -> int:
        return self.box[2] - self.box[0]

    @property
    def area(self) -> int:
        return self.width * (self.box[3] - self.box[1])


def is_big_enough(box: tuple[int, int, int, int], min_width: int) -> bool:
    """A far-away (small) vehicle's plate can't be read, so skip it."""
    return (box[2] - box[0]) >= min_width


def crop_with_padding(frame: np.ndarray, box: tuple[int, int, int, int], pad: float = 0.05) -> np.ndarray:
    """Cut the box out of the frame, a little bigger (pad = 5% each side), never outside the frame."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    px = int((x2 - x1) * pad)
    py = int((y2 - y1) * pad)
    x1, y1 = max(0, x1 - px), max(0, y1 - py)
    x2, y2 = min(w, x2 + px), min(h, y2 + py)
    return frame[y1:y2, x1:x2].copy()


def photo_score(crop: np.ndarray) -> float:
    """How good is this photo? Bigger and sharper = better.
    Sharpness = Laplacian variance (blurry photo -> small number). Size = sqrt of pixel count."""
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)  # pylint: disable=no-member
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()  # pylint: disable=no-member
    size = (crop.shape[0] * crop.shape[1]) ** 0.5
    return size * np.log1p(sharpness)


def colour_hist(crop: np.ndarray) -> np.ndarray | None:
    """Colour 'fingerprint' of a vehicle photo (hue + saturation histogram), used to re-find the same
    vehicle after the tracker lost it. Compare two with hist_similarity (1.0 = same colours)."""
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def hist_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    return float(cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_CORREL))


FALLBACK_TRACKER = str(ROOT / "config" / "trackers" / "anpr_bytetrack.yaml")


class VehicleDetector:
    """YOLO11 + BoT-SORT (ReID) / ByteTrack. One object per video (it remembers ids between frames).

    Id stability:
    - weak boxes (down to track_conf) go to the tracker, so a partly hidden vehicle KEEPS its id
      (the tracker only makes a NEW id from a confident box, see new_track_thresh in the tracker yaml)
    - a track is only reported after it was seen at least once with conf >= conf (no ghost vehicles)
    """

    def __init__(
        self,
        model_path: str = "models/yolo11m.pt",
        conf: float = 0.4,
        min_width: int = 80,
        imgsz: int = 1280,
        device: str | None = None,  # None = auto, "cpu", or "0" for GPU
        tracker: str = FALLBACK_TRACKER,
        track_conf: float = 0.1,
    ):
        self.model_path = model_path
        self.model = YOLO(model_path)
        self.conf = conf
        self.min_width = min_width
        self.imgsz = imgsz
        self.device = device
        self.tracker = tracker
        self.track_conf = min(track_conf, conf)
        self.confirmed: set[int] = set()
        # Warm-up on a blank image so the first real frame is not slow.
        self.model.predict(np.zeros((720, 1280, 3), dtype=np.uint8), imgsz=imgsz, device=device, verbose=False)

    def _run(self, frame: np.ndarray):
        return self.model.track(
            frame,
            persist=True,  # keep the same ids from frame to frame
            tracker=self.tracker,
            classes=list(VEHICLE_CLASSES),
            conf=self.track_conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

    def track(self, frame: np.ndarray) -> list[Vehicle]:
        try:
            results = self._run(frame)
        except Exception as e:  # e.g. this ultralytics version can't do BoT-SORT ReID
            if self.tracker == FALLBACK_TRACKER:
                raise
            print(f"Tracker {self.tracker} failed ({e}). Using {FALLBACK_TRACKER} instead.")
            self.tracker = FALLBACK_TRACKER
            self.model = YOLO(self.model_path)  # fresh model = fresh tracker state
            results = self._run(frame)
        boxes = results[0].boxes
        if boxes is None or boxes.id is None:  # no vehicle has an id yet
            return []

        vehicles: list[Vehicle] = []
        for xyxy, tid, cls, cf in zip(boxes.xyxy.tolist(), boxes.id.tolist(), boxes.cls.tolist(), boxes.conf.tolist()):
            tid = int(tid)
            if cf >= self.conf:
                self.confirmed.add(tid)
            if tid not in self.confirmed:  # only weak boxes so far -> not a real vehicle yet
                continue
            box = tuple(int(v) for v in xyxy)
            if not is_big_enough(box, self.min_width):
                continue
            vehicles.append(Vehicle(tid, VEHICLE_CLASSES[int(cls)], float(cf), box))
        return vehicles
