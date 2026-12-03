"""Draw counting lines AND zones on a camera, then save them to config/cameras.yaml.

    python -m src.tools.setup_camera --camera cam1

Everything already saved for the camera is shown, so you can keep, fix or remove it.

  L                line mode: click A, click B, click a point on the IN side
  Z                zone mode: click corners, ENTER (or click near corner 1) to close
  BACKSPACE        undo last click (if nothing is being drawn: reopen the last line/zone)
  R                remove ALL lines and zones on screen
  S                save. What is on screen REPLACES all lines and zones of this camera
  Q                quit without saving

New lines are named E1, E2, ... and new zones Z1, Z2, ... (next free number).
New lines count both ways (role: both); change "role" in cameras.yaml if needed.
Zones watch vehicles for loitering: new zones warn after 20 s; change "loiter_seconds"
in cameras.yaml per zone.
Works on files and live cameras (grabs one frame).
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2

from src.config import DEFAULT_CONFIG_PATH, LineConfig, ZoneConfig, load_config, save_shapes
from src.core.geometry import side_of_line
from src.pipeline import overlay
from src.sources.video_source import VideoSource
from src.zones import draw as zone_draw

WINDOW = "setup camera"
KEY_ENTER, KEY_BACKSPACE = 13, 8
CLOSE_DISTANCE_PX = 15  # a click this close to corner 1 closes the zone

PixelPoint = tuple[int, int]
Mode = Literal["line", "zone"]


@dataclass
class Shape:
    """One finished line (points = A, B, IN side) or zone (points = corners)."""

    id: str
    points: list[PixelPoint]
    old: LineConfig | ZoneConfig | None = None  # what was in the config, to keep its settings


def next_id(prefix: str, used: list[str]) -> str:
    n = 1
    while f"{prefix}{n}" in used:
        n += 1
    return f"{prefix}{n}"


def is_near(a: PixelPoint, b: PixelPoint, dist: float = CLOSE_DISTANCE_PX) -> bool:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 <= dist * dist


def in_sign(a: PixelPoint, b: PixelPoint, in_point: PixelPoint) -> int:
    return 1 if side_of_line(in_point, a, b) > 0 else -1


def to_line_config(s: Shape, w: int, h: int) -> LineConfig:
    a, b, inp = [(round(x / w, 4), round(y / h, 4)) for x, y in s.points]
    keep = s.old.model_dump(exclude={"id", "a", "b", "in_point"}) if s.old else {}
    return LineConfig(id=s.id, a=a, b=b, in_point=inp, **keep)


def to_zone_config(s: Shape, w: int, h: int) -> ZoneConfig:
    pts = [(round(x / w, 4), round(y / h, 4)) for x, y in s.points]
    keep = s.old.model_dump(exclude={"id", "points"}) if s.old else {}
    return ZoneConfig(id=s.id, points=pts, **keep)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--camera", help="camera id. Default: first camera")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    cam = cfg.camera(args.camera) if args.camera else cfg.cameras[0]
    base = VideoSource(cam.resolved_source, max_width=cfg.max_width).read_one()
    h, w = base.shape[:2]

    def px(p: tuple[float, float]) -> PixelPoint:
        return (int(p[0] * w), int(p[1] * h))

    lines = [Shape(ln.id, [px(ln.a), px(ln.b), px(ln.in_point)], ln) for ln in cam.lines]
    zones = [Shape(z.id, [px(p) for p in z.points], z) for z in cam.zones]
    current: list[PixelPoint] = []
    reopened: list[Shape] = []  # the shape being re-edited (keeps its id + settings), max 1
    mode: Mode = "line" if not cam.lines else "zone"

    def current_id() -> str:
        if reopened:
            return reopened[0].id
        if mode == "line":
            return next_id("E", [s.id for s in lines])
        return next_id("Z", [s.id for s in zones])

    def finish_current() -> None:
        old = reopened[0].old if reopened else None
        (lines if mode == "line" else zones).append(Shape(current_id(), list(current), old))
        current.clear()
        reopened.clear()

    def help_text() -> str:
        n = len(current)
        if mode == "line":
            step = ["click point A", "click point B", "click the IN side"][n]
        elif n < 3:
            step = f"click corner {n + 1}"
        else:
            step = "more corners, or ENTER to close"
        return f"{mode.upper()} {current_id()}: {step}"

    def redraw() -> None:
        img = base.copy()
        for i, s in enumerate(zones):
            zone_draw.draw_zone_shape(img, s.points, zone_draw.zone_colour(i), s.id)
        for s in lines:
            a, b, inp = s.points
            overlay.draw_line_shape(img, a, b, in_sign(a, b, inp), s.id)

        # what is being drawn right now
        for j in range(1, len(current)):
            if mode == "zone" or j == 1:  # line mode: only A-B is a line, the 3rd click is a dot
                cv2.line(img, current[j - 1], current[j], overlay.YELLOW, 2)
        for j, p in enumerate(current, 1):
            cv2.circle(img, p, 6, overlay.RED, -1)
            label = ["A", "B", "IN"][j - 1] if mode == "line" else str(j)
            cv2.putText(img, label, (p[0] + 8, p[1] - 8), overlay.FONT, 0.6, overlay.YELLOW, 2)

        cv2.rectangle(img, (0, 0), (img.shape[1], 70), (0, 0, 0), -1)
        cv2.putText(img, f"{cam.id}  lines: {len(lines)}  zones: {len(zones)}  |  {help_text()}",
                    (10, 28), overlay.FONT, 0.7, overlay.YELLOW, 2)
        cv2.putText(img, "L = line  Z = zone  BACKSPACE = undo  R = clear all  S = save  Q = quit",
                    (10, 58), overlay.FONT, 0.55, overlay.WHITE, 1)
        cv2.imshow(WINDOW, img)

    def on_click(event, x, y, flags, param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if mode == "zone" and len(current) >= 3 and is_near((x, y), current[0]):
            finish_current()
        else:
            current.append((x, y))
            if mode == "line" and len(current) == 3:
                finish_current()
        redraw()

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_click)
    redraw()

    saved = False
    while True:
        key = cv2.waitKey(50) & 0xFF
        if key == ord("q"):
            break
        if key in (ord("l"), ord("z")):
            mode = "line" if key == ord("l") else "zone"
            current.clear()  # switching mode drops a half-drawn shape
            reopened.clear()
            redraw()
        if key == ord("r"):
            lines.clear()
            zones.clear()
            current.clear()
            reopened.clear()
            redraw()
        if key == KEY_BACKSPACE:
            shapes = lines if mode == "line" else zones
            if current:
                current.pop()
            elif shapes:
                reopened[:] = [shapes.pop()]  # reopen the last one for editing
                current.extend(reopened[0].points)
                if mode == "line":
                    current.pop()  # drop the IN point so the next click sets it again
            redraw()
        if key == KEY_ENTER and mode == "zone" and len(current) >= 3:
            finish_current()
            redraw()
        if key == ord("s"):
            if current:
                print("Finish or undo (BACKSPACE) what you are drawing before saving.")
                continue
            line_cfgs = [to_line_config(s, w, h) for s in lines]
            zone_cfgs = [to_zone_config(s, w, h) for s in zones]
            save_shapes(cam.id, line_cfgs, zone_cfgs, args.config)
            print(f"Saved on camera {cam.id}: "
                  f"{len(line_cfgs)} line(s) {[ln.id for ln in line_cfgs]}, "
                  f"{len(zone_cfgs)} zone(s) {[z.id for z in zone_cfgs]}  -> {args.config}")
            saved = True
            break

    cv2.destroyAllWindows()
    return 0 if saved else 1


if __name__ == "__main__":
    sys.exit(main())
