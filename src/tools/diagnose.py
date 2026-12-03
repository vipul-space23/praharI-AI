"""Check line placement and counting on one camera.

Runs the real pipeline (detector + tracker + counters), then
  - prints one row per track ID and line
  - saves storage/output/diagnose_<camera>.jpg with every count-point path drawn

    python -m src.tools.diagnose                       # first enabled camera
    python -m src.tools.diagnose --camera cam2 --max-frames 600
"""

import argparse
import sys
import threading
from collections import defaultdict
from pathlib import Path

import cv2

from src.config import DEFAULT_CONFIG_PATH, load_config
from src.core.geometry import distance_to_line, projection_t, side_of_line
from src.core.types import Point
from src.logging_setup import setup_logging
from src.paths import OUTPUT_DIR
from src.pipeline import overlay
from src.pipeline.camera_worker import CameraWorker


def offset_line(a: Point, b: Point, d: float) -> tuple[Point, Point]:
    """The line a-b shifted sideways by d pixels."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    nx, ny = -dy / length * d, dx / length * d
    return (a[0] + nx, a[1] + ny), (b[0] + nx, b[1] + ny)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--camera", help="camera id. Default: first enabled camera")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = whole file (needed for live)")
    ap.add_argument("--log-level", default="WARNING")
    args = ap.parse_args(argv)

    setup_logging(args.log_level)
    cfg = load_config(args.config)
    cam = cfg.camera(args.camera) if args.camera else cfg.enabled_cameras[0]
    if cam.resolved_source and args.max_frames == 0 and _is_live(cam.resolved_source):
        print("Live source: pass --max-frames (e.g. 750 = ~30 s at 25 fps)")
        return 2

    worker = CameraWorker(cam, cfg, on_event=lambda e: None, render=False)
    paths: dict[int, list[Point]] = defaultdict(list)
    events_by_key: dict[tuple[str, int], list[str]] = defaultdict(list)
    ever_moved: set[int] = set()  # IDs that passed the motion check at least once
    first = None
    frames = frames_with_people = 0
    stop = threading.Event()

    print(f"Camera {cam.id}: {worker.source}")
    try:
        for frame in worker.source.frames(stop):
            if first is None:
                first = frame.image.copy()
            result = worker.process(frame)
            frames += 1
            if result.tracks:
                frames_with_people += 1
            for t in result.tracks:
                paths[t.track_id].append((t.x, t.y))
            ever_moved.update(result.moving_ids)
            for e in result.events:
                events_by_key[(e.line_id, e.track_id)].append(e.direction.upper())
            if frames % 100 == 0:
                print(f"  ...frame {frames}")
            if args.max_frames and frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("stopped early")
    finally:
        stop.set()

    if first is None:
        print("No frames read.")
        return 1

    h, w = first.shape[:2]
    print(f"\nWorking size {w}x{h}   Frames: {frames}   Frames with a tracked person: "
          f"{frames_with_people}   Track IDs: {len(paths)}")
    print("raw flip = count point seen on both sides | in range = points between A and B")
    print("min dist = closest the count point got to the line (px) | counted = what the counter did")
    print(f"moved = passed the motion check (moved >= {worker.motion.min_move_px:g} px); "
          "False = still object, never counted\n")

    img = first.copy()
    for c in worker.counters:
        print(f"Line {c.line_id}  A={overlay.ipt(c.a)} B={overlay.ipt(c.b)}  "
              f"min_distance_px={c.min_distance_px}")
        print(f"{'ID':>5} {'pts':>5} {'moved':>6} {'raw flip':>9} {'in range':>9} {'min dist':>9}  counted")
        for tid, pts in sorted(paths.items()):
            raw_flip = len({side_of_line(p, c.a, c.b) > 0 for p in pts}) > 1
            in_range = sum(1 for p in pts if 0.0 <= projection_t(p, c.a, c.b) <= 1.0)
            md = min(distance_to_line(p, c.a, c.b) for p in pts)
            counted = ",".join(events_by_key[(c.line_id, tid)]) or "-"
            print(f"{tid:>5} {len(pts):>5} {str(tid in ever_moved):>6} {str(raw_flip):>9} {in_range:>9} {md:>9.1f}  {counted}")
        print(f"FINAL {c.line_id}: IN={c.count_in} OUT={c.count_out} INSIDE={c.inside}\n")

        for d in (c.min_distance_px, -c.min_distance_px):  # "too close" band
            p, q = offset_line(c.a, c.b, d)
            cv2.line(img, overlay.ipt(p), overlay.ipt(q), overlay.ORANGE, 1)
        cv2.line(img, overlay.ipt(c.a), overlay.ipt(c.b), overlay.YELLOW, 3)
        cv2.putText(img, c.line_id, overlay.ipt(c.a), overlay.FONT, 0.7, overlay.YELLOW, 2)
        overlay.draw_in_arrow(img, c.a, c.b, c.in_sign)

    for tid, pts in paths.items():
        colour = overlay.colour_for(tid)
        for p, q in zip(pts, pts[1:]):
            cv2.line(img, overlay.ipt(p), overlay.ipt(q), colour, 2)
        cv2.circle(img, overlay.ipt(pts[0]), 4, colour, -1)  # start
        cv2.circle(img, overlay.ipt(pts[-1]), 6, overlay.WHITE, -1)  # end
        cv2.putText(img, str(tid), overlay.ipt(pts[-1]), overlay.FONT, 0.5, colour, 2)

    out = OUTPUT_DIR / f"diagnose_{cam.id}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)  # storage/ may not exist yet
    cv2.imwrite(str(out), img)
    print(f"Saved {out}  (small dot = path start, white dot = path end)")
    return 0


def _is_live(url: str) -> bool:
    from src.sources.video_source import is_live

    return is_live(url)


if __name__ == "__main__":
    sys.exit(main())
