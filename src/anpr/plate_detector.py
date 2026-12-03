"""Step 2 of ANPR: find the number plate INSIDE a vehicle photo.

Model: models/plate_yolo11s.pt (YOLO11, 1 class: License_Plate).

Example:
    pd = PlateDetector("models/plate_yolo11s.pt")
    plates = pd.detect([car_crop1, car_crop2])   # one answer per crop
    plates[0]  ->  Plate(conf=0.81, box=(40, 300, 170, 340))   or None (no plate seen)
"""

from dataclasses import dataclass

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class Plate:
    conf: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 inside the VEHICLE crop

    @property
    def width(self) -> int:
        return self.box[2] - self.box[0]


def looks_like_plate(box: tuple[int, int, int, int], vehicle_width: int,
                     min_width: int = 40, max_part: float = 0.6) -> bool:
    """Throw away boxes that can't be a real plate.
    - too small (narrower than min_width px): can't be read anyway
    - wrong shape: real plates are 1x..6x wider than tall (two-line bike plate ~1.2x, car plate ~2-5x)
    - too big: a plate is never wider than 60% of its vehicle
    Example: 141x44 on a 722 px car -> True.  30x27 -> False (too small).  218x169 on 227 px truck -> False."""
    w, h = box[2] - box[0], box[3] - box[1]
    if w < min_width or h <= 0:
        return False
    if not (1.0 <= w / h <= 6.0):
        return False
    return w <= max_part * vehicle_width


def plate_score(plate_crop: np.ndarray, conf: float) -> float:
    """How readable is this plate? Wider + sharper + more confident = better."""
    if plate_crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    return plate_crop.shape[1] * np.log1p(sharpness) * conf


class PlateDetector:
    def __init__(
        self,
        model_path: str = "models/plate_yolo11s.pt",
        conf: float = 0.4,
        min_width: int = 40,  # plates narrower than this (pixels) = too small, ignore
        imgsz: int = 640,
        device: str | None = None,
    ):
        self.model = YOLO(model_path)
        self.conf = conf
        self.min_width = min_width
        self.imgsz = imgsz
        self.device = device
        # Warm-up so the first real call is not slow.
        self.model.predict(np.zeros((320, 320, 3), dtype=np.uint8), imgsz=imgsz, device=device, verbose=False)

    def detect(self, crops: list[np.ndarray]) -> list[Plate | None]:
        """One call for all vehicle crops of a frame. Returns the best plate per crop, or None."""
        return [p for p, _ in self.detect_with_hint(crops)]

    def detect_with_hint(self, crops: list[np.ndarray], hint_conf: float = 0.05) -> list[tuple[Plate | None, float]]:
        """Like detect(), plus a 'hint' per crop = the highest score of ANY plate-like box, even a weak,
        tiny or odd-shaped one (hint_conf .. conf). A hint means 'maybe a hidden / dirty / blurry plate'.
        Used by the no-plate alarm: a vehicle with any real hint is never called 'no plate'.
        Example: plate half-covered by a bike -> (None, 0.22).  Really no plate -> (None, 0.0)."""
        if not crops:
            return []
        low = min(self.conf, hint_conf)
        results = self.model.predict(crops, conf=low, imgsz=self.imgsz, device=self.device, verbose=False)
        out: list[tuple[Plate | None, float]] = []
        for crop, r in zip(crops, results):
            best: Plate | None = None
            hint = 0.0
            for xyxy, cf in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                hint = max(hint, float(cf))
                p = Plate(float(cf), tuple(int(v) for v in xyxy))
                if p.conf < self.conf or not looks_like_plate(p.box, crop.shape[1], self.min_width):
                    continue
                if best is None or p.conf > best.conf:
                    best = p  # several plates found -> keep the most confident one
            out.append((best, hint))
        return out
