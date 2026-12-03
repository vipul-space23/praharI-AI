"""Person (and vehicle) detector. Only this file imports YOLO."""

from typing import Protocol

import numpy as np
from ultralytics import YOLO

from src.core.types import Detection

PERSON_CLASS = 0
# COCO classes used by zones (vehicle loitering). Number -> name shown on screen.
VEHICLE_CLASSES = {2: "car", 3: "motorbike", 5: "bus", 7: "truck"}


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...


class YoloDetector:
    """YOLO detector for the given classes (default: people only).
    Create one per camera thread (YOLO is not thread-safe)."""

    def __init__(
        self,
        model_path: str = "models/yolov8n.pt",
        conf: float = 0.4,
        imgsz: int = 1280,
        device: str | None = None,  # None = auto, "cpu", or "0" for first GPU
        classes: list[int] | None = None,  # None = people only
    ):
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.classes = classes or [PERSON_CLASS]
        # The first predict loads the model onto the GPU and takes seconds.
        # Do it now, so the first real frame is not late.
        self.detect(np.zeros((720, 1280, 3), dtype=np.uint8))

    def detect(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            frame,
            classes=self.classes,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        detections: list[Detection] = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(Detection(x1, y1, x2, y2, float(box.conf[0]), int(box.cls[0])))
        return detections
