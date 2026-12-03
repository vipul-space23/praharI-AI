"""Plain data types shared by every layer. No OpenCV, no ML imports here."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

Point = tuple[float, float]
Direction = Literal["in", "out"]


@dataclass(frozen=True)
class Detection:
    """One box from the detector, in working-frame pixels."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int = 0  # YOLO class: 0 person, 2 car, 3 motorbike, 5 bus, 7 truck

    @property
    def center(self) -> Point:
        """Centre of the box (the point used for counting)."""
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


@dataclass(frozen=True)
class Track:
    """A tracked person or vehicle. (x, y) is the count point: box centre, or the feet for
    people when counting.count_point is "bottom"."""

    track_id: int
    x: float
    y: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2
    cls: int = 0  # same class numbers as Detection


@dataclass(frozen=True)
class CrossingEvent:
    """One person crossing one line. This is what gets published later (Redis)."""

    camera_id: str
    line_id: str
    track_id: int
    direction: Direction
    frame_no: int
    timestamp: float  # unix seconds


EventHandler = Callable[[CrossingEvent], None]
