"""Drawing for zones. Display only, no logic.

  - zone: light fill + outline + name. Turns RED with "WARNING Z1" while a vehicle loiters
  - vehicles inside a zone: box + "car 12s" (red once over the limit)
  - red banner at the top: "WARNING  Z1 Z2" (every zone with a loitering vehicle)
  - panel row per zone under the line counts: "Z1  vehicles 2  loitering 1"
"""

import cv2
import numpy as np

from src.core.types import Point, Track
from src.vision.detector import VEHICLE_CLASSES
from src.zones.loitering import LoiterZone

FONT = cv2.FONT_HERSHEY_SIMPLEX
RED = (0, 0, 255)
WHITE = (255, 255, 255)
# Zone colours (BGR), same order in setup_camera and the count window
ZONE_COLOURS = [(255, 200, 0), (0, 200, 255), (200, 0, 255), (0, 255, 120), (255, 80, 80),
                (80, 160, 255)]


def zone_colour(index: int) -> tuple[int, int, int]:
    return ZONE_COLOURS[index % len(ZONE_COLOURS)]


def draw_zone_shape(img: np.ndarray, polygon: list[Point], colour: tuple[int, int, int],
                    label: str, fill: float = 0.25) -> None:
    """A zone: light fill + outline + label in the middle."""
    pts = np.array(polygon, np.int32)
    x, y, w, h = cv2.boundingRect(pts)
    x2, y2 = min(x + w, img.shape[1]), min(y + h, img.shape[0])
    x, y = max(x, 0), max(y, 0)
    if x2 > x and y2 > y:  # blend only the zone's box, not the whole frame (cheaper)
        roi = img[y:y2, x:x2]
        filled = roi.copy()
        cv2.fillPoly(filled, [pts - [x, y]], colour)
        cv2.addWeighted(filled, fill, roi, 1 - fill, 0, dst=roi)
    cv2.polylines(img, [pts], True, colour, 2)
    cx, cy = pts.mean(axis=0).astype(int)
    cv2.putText(img, label, (cx - 30, cy), FONT, 0.8, (0, 0, 0), 4)
    cv2.putText(img, label, (cx - 30, cy), FONT, 0.8, colour, 2)


def draw_zone(img: np.ndarray, z: LoiterZone, index: int) -> None:
    if z.alarm:
        draw_zone_shape(img, z.polygon, RED, f"WARNING {z.zone_id}", fill=0.4)
    else:
        draw_zone_shape(img, z.polygon, zone_colour(index), z.zone_id)


def draw_vehicles(img: np.ndarray, vehicles: list[Track], zones: list[LoiterZone]) -> None:
    """Only vehicles inside a zone are drawn, with how long they have been there."""
    for z_index, z in enumerate(zones):
        timers = z.timers()
        for v in vehicles:
            if v.track_id not in timers:
                continue
            secs = timers[v.track_id]
            over = secs >= z.loiter_seconds
            colour = RED if over else zone_colour(z_index)
            x1, y1, x2, y2 = v.box
            cv2.rectangle(img, (x1, y1), (x2, y2), colour, 3 if over else 2)
            label = f"{VEHICLE_CLASSES.get(v.cls, 'vehicle')} {secs:.0f}s"
            cv2.putText(img, label, (x1, max(15, y1 - 6)), FONT, 0.55, (0, 0, 0), 4)
            cv2.putText(img, label, (x1, max(15, y1 - 6)), FONT, 0.55, colour, 2)


def draw_warning_banner(img: np.ndarray, zones: list[LoiterZone]) -> None:
    """Red bar at the top middle: "WARNING  Z1 Z2"."""
    names = [z.zone_id for z in zones if z.alarm]
    if not names:
        return
    text = "WARNING  " + " ".join(names)
    (tw, th), _ = cv2.getTextSize(text, FONT, 1.0, 2)
    x = (img.shape[1] - tw) // 2
    cv2.rectangle(img, (x - 15, 5), (x + tw + 15, 15 + th + 10), RED, -1)
    cv2.putText(img, text, (x, 12 + th), FONT, 1.0, WHITE, 2)


def draw_zone_panel(img: np.ndarray, zones: list[LoiterZone], top: int = 140) -> None:
    """Under the line counts: one row per zone, "Z1  vehicles 2  loitering 1"."""
    if not zones:
        return
    cv2.rectangle(img, (0, top), (300, top + 10 + 28 * len(zones)), (0, 0, 0), -1)
    for i, z in enumerate(zones):
        y = top + 30 + 28 * i
        colour = RED if z.alarm else zone_colour(i)
        cv2.putText(img, f"{z.zone_id}  vehicles {z.vehicles_inside}  loitering {z.loitering}",
                    (10, y), FONT, 0.6, colour, 2)
