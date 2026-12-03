"""Run several cameras at once: one thread per camera, display on the main thread."""

import logging
import threading
import time
from pathlib import Path

import cv2

from src.config import AppConfig, CameraConfig
from src.core.types import EventHandler
from src.pipeline.camera_worker import CameraWorker, log_event

log = logging.getLogger(__name__)

STATUS_EVERY_S = 30.0


def run_cameras(
    cfg: AppConfig,
    cameras: list[CameraConfig],
    display: bool = True,
    save_dir: Path | None = None,
    on_event: EventHandler = log_event,
) -> list[CameraWorker]:
    """Start every camera, block until all finish, Ctrl+C or 'q'. Returns the workers."""
    if not cameras:
        raise ValueError("no cameras to run (check 'enabled' in the config)")

    stop = threading.Event()
    workers = [
        CameraWorker(
            cam, cfg, on_event=on_event, render=display,
            save_path=(save_dir / f"{cam.id}_count.mp4") if save_dir else None,
        )
        for cam in cameras
    ]
    threads = [
        threading.Thread(target=w.run, args=(stop,), name=f"cam-{w.id}", daemon=True)
        for w in workers
    ]
    for t in threads:
        t.start()
    log.info("started %d camera(s): %s", len(workers), [w.id for w in workers])
    if display:
        log.info("press q in a video window to stop")

    next_status = time.monotonic() + STATUS_EVERY_S
    try:
        while any(t.is_alive() for t in threads):
            if display:
                for w in workers:
                    img = w.latest_frame()
                    if img is not None:
                        cv2.imshow(f"count - {w.id}", img)
                if cv2.waitKey(30) & 0xFF == ord("q"):
                    log.info("q pressed, stopping")
                    stop.set()
            else:
                time.sleep(0.5)

            if time.monotonic() >= next_status:
                for w in workers:
                    log.info("status %s: %s", w.id, w.summary())
                next_status = time.monotonic() + STATUS_EVERY_S
    except KeyboardInterrupt:
        log.info("Ctrl+C, stopping")
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=15)
        if display:
            cv2.destroyAllWindows()

    return workers
