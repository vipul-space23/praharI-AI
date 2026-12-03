"""Count people on one or more cameras (video files or live RTSP).

    python -m src.tools.run_count                      # all enabled cameras, with windows
    python -m src.tools.run_count --camera cam1        # just one camera
    python -m src.tools.run_count --headless --save    # no windows, save storage/output/<cam>_count.mp4
"""

import argparse
import logging
import sys
from pathlib import Path

from src.config import DEFAULT_CONFIG_PATH, load_config
from src.logging_setup import setup_logging
from src.paths import OUTPUT_DIR
from src.pipeline.runner import run_cameras

log = logging.getLogger("run_count")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--camera", action="append", help="camera id (repeatable). Default: all enabled")
    ap.add_argument("--headless", action="store_true", help="no video windows")
    ap.add_argument("--save", action="store_true", help="save annotated video to output/")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)

    setup_logging(args.log_level)
    cfg = load_config(args.config)
    cameras = [cfg.camera(c) for c in args.camera] if args.camera else cfg.enabled_cameras

    workers = run_cameras(
        cfg, cameras,
        display=not args.headless,
        save_dir=OUTPUT_DIR if args.save else None,
    )

    print("-" * 60)
    for w in workers:
        print(f"{w.id:<10} {w.summary()}")
        for c in w.counters:
            print(f"    line {c.line_id}: IN={c.count_in} OUT={c.count_out}")
        for z in w.zones:
            print(f"    zone {z.zone_id}: vehicles={z.vehicles_inside} loitering={z.loitering}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
