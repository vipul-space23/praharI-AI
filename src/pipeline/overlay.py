"""Drawing on frames (people boxes, lines, counts). Display only, no logic.

Shared by the count window (run_count) and the setup tool (setup_camera), so lines
look the same in both. Zone drawing lives in src/zones/draw.py.
"""

import cv2
import numpy as np

from src.core.line_counter import LineCrossingCounter
from src.core.types import Point, Track

YELLOW = (0, 255, 255)
RED = (0, 0, 255)
GREEN = (0, 255, 0)
ORANGE = (0, 128, 255)
CYAN = (255, 200, 0)
WHITE = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def ipt(p: Point) -> tuple[int, int]:
    return (int(p[0]), int(p[1]))


def colour_for(track_id: int) -> tuple[int, int, int]:
    return ((track_id * 67) % 255, (track_id * 131) % 255, (track_id * 199) % 255)


def draw_in_arrow(img: np.ndarray, a: Point, b: Point, in_sign: int) -> None:
    """Arrow from the middle of the line pointing to the IN side."""
    mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    # normal (-dy, dx) points to the side where side_of_line() > 0
    nx, ny = -dy / length * in_sign, dx / length * in_sign
    tip = (int(mx + nx * 50), int(my + ny * 50))
    cv2.arrowedLine(img, ipt((mx, my)), tip, CYAN, 2, tipLength=0.3)
    cv2.putText(img, "IN", (tip[0] + 6, tip[1]), FONT, 0.7, CYAN, 2)


def draw_line_shape(img: np.ndarray, a: Point, b: Point, in_sign: int, label: str,
                    colour: tuple[int, int, int] = RED) -> None:
    """A counting line: thick line A-B, its name, and the IN arrow."""
    cv2.line(img, ipt(a), ipt(b), colour, 3)
    cv2.putText(img, label, ipt(a), FONT, 0.6, YELLOW, 2)
    draw_in_arrow(img, a, b, in_sign)


def draw_line(img: np.ndarray, c: LineCrossingCounter, flash: bool = False) -> None:
    draw_line_shape(img, c.a, c.b, c.in_sign, c.line_id, YELLOW if flash else RED)


GREY = (140, 140, 140)


def draw_tracks(img: np.ndarray, tracks: list[Track], moving_ids: set[int] | None = None) -> None:
    """Moving tracks in colour. Still ones (not passed the motion check) thin grey, "still"."""
    for t in tracks:
        x1, y1, x2, y2 = t.box
        if moving_ids is not None and t.track_id not in moving_ids:
            cv2.rectangle(img, (x1, y1), (x2, y2), GREY, 1)
            cv2.putText(img, f"ID {t.track_id} still", (x1, max(15, y1 - 6)), FONT, 0.45, GREY, 1)
            continue
        colour = colour_for(t.track_id)
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
        cv2.putText(img, f"ID {t.track_id}", (x1, max(15, y1 - 6)), FONT, 0.5, colour, 2)
        cv2.circle(img, ipt((t.x, t.y)), 6, GREEN, -1)


def draw_counts(img: np.ndarray, camera_id: str, counters: list[LineCrossingCounter],
                fps: float) -> int:
    """Top-left panel: one row per line ("E1  IN 3  OUT 2"), then the total of all lines.

    Returns the panel's bottom y, so the zone panel can go right under it.
    """
    total_in = sum(c.count_in for c in counters)
    total_out = sum(c.count_out for c in counters)
    inside = max(0, total_in - total_out)
    bottom = 40 + 28 * len(counters) + 75
    cv2.rectangle(img, (0, 0), (300, bottom), (0, 0, 0), -1)
    cv2.putText(img, f"{camera_id}  {fps:.1f} fps", (10, 25), FONT, 0.6, WHITE, 1)
    y = 25
    for c in counters:
        y += 28
        cv2.putText(img, c.line_id, (10, y), FONT, 0.6, YELLOW, 2)
        cv2.putText(img, f"IN {c.count_in}", (70, y), FONT, 0.6, GREEN, 2)
        cv2.putText(img, f"OUT {c.count_out}", (170, y), FONT, 0.6, ORANGE, 2)
    y += 10
    cv2.line(img, (10, y), (290, y), (90, 90, 90), 1)
    y += 28
    cv2.putText(img, f"TOTAL IN: {total_in}", (10, y), FONT, 0.7, GREEN, 2)
    cv2.putText(img, f"OUT: {total_out}", (190, y), FONT, 0.7, ORANGE, 2)
    y += 30
    cv2.putText(img, f"INSIDE: {inside}", (10, y), FONT, 0.7, WHITE, 2)
    return bottom


def draw_status(img: np.ndarray, text: str) -> None:
    cv2.putText(img, text, (10, img.shape[0] - 15), FONT, 0.7, RED, 2)
