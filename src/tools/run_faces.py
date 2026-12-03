"""Face recognition on video files or a live camera: DETECTED (in the db), UNSURE (maybe,
nothing stored, photo in crops/unsure/) or NOT_FOUND (stored as a new person).
Saves to SQLite + JSON + photos.
    python -m src.tools.run_faces data/faces/face.mp4 --found-at 0.50 --new-below 0.40
    python -m src.tools.run_faces data/faces/face.mp4 --model buffalo_l   # the older, faster model
Who came on a day:  python -m src.tools.faces_report --date 2026-11-28

Video files:
    python -m src.tools.run_faces data/faces/face.mp4 --reset --show   # forget all, watch live
    python -m src.tools.run_faces data/faces/clip1.mp4 data/faces/clip2.mp4
    python -m src.tools.run_faces data/faces/face.mp4 --start 14 --end 24 --show

Any live link directly (YouTube at 1080p, RTSP, http). Stop with q or Ctrl+C:
    python -m src.tools.run_faces --url https://www.youtube.com/live/GnOIWxtAhaw --show

Live camera from config/cameras.yaml (YouTube / RTSP / webcam). Stop with q or Ctrl+C:
    python -m src.tools.run_faces --camera cam2 --show
    python -m src.tools.run_faces --camera cam2 --save                 # + storage/output/faces_cam2.mp4

Several sources AT THE SAME TIME (one thread + window each, one shared database):
    python -m src.tools.run_faces data/faces/face.mp4 data/faces/clip1.mp4 data/faces/clip2.mp4 --parallel --show
    python -m src.tools.run_faces ... --parallel --stagger 15   # 2nd starts 15 s later, 3rd 30 s
    # same video as 3 cameras (3 floors), cam2 20 s later, cam3 40 s later:
    # cam1 stores the people (NEW), cam2 + cam3 should FIND them (DETECTED)
    python -m src.tools.run_faces data/faces/face.mp4 data/faces/face.mp4 data/faces/face.mp4 --name cam1 --name cam2 --name cam3 --parallel --stagger 20 --end 30 --show
    python -m src.tools.run_faces --camera cam1 --camera cam2 --show   # 2+ cameras = parallel

History-sheeters (people NOT allowed): put their photos in data/history_sheeters/ (name.jpg or
name/*.jpg). Seen on a camera -> RED CIRCLE + alert (storage/faces/history_sheeter_alerts/,
table history_sheeter_alerts, view history_sheeter_tracking). Manage the list:
    python -m src.tools.history_sheeters sync | list | alerts

Results in storage/faces/:  faces.db (SQLite), faces.jsonl, persons/person_0001_cam1_<time>.jpg
Each person is logged once per VISIT per camera, when they leave the picture. Gone from the
camera longer than --revisit-after (10 s), then back = a new visit = a new row. ONE photo per
person, saved the first time they are seen (never replaced); UNSURE photos in crops/unsure/.
"""

import argparse
import logging
import re
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.faces.db import FaceDB
from src.faces.engine import FaceEngine
from src.faces.logger import FaceLogger, show_path
from src.faces.engine import MODELS
from src.faces.history_sheeters import RED, HistorySheeters, SheeterHit, red_circle
from src.faces.matcher import (DETECTED, NOT_FOUND, UNSURE, FaceMatcher, Match, lines_for,
                               normalise)
from src.faces.tracker import FaceTrack, FaceTracker
from src.logging_setup import setup_logging
from src.paths import (FACES_DIR, HISTORY_SHEETERS_DIR, OUTPUT_DIR, SHEETER_ALERTS_DIR,
                       from_root)

log = logging.getLogger("run_faces")

LIVE_MAX_WIDTH = 1920  # live frames: keep up to full HD (faces need pixels)
YOUTUBE_FACE_HEIGHT = 1080  # ask YouTube for 1080p (people counting uses 720p)
YOUTUBE_ID_RE = re.compile(r"(?:v=|/live/|youtu\.be/|/shorts/)([\w-]{11})")


def url_camera_id(url: str, n: int) -> str:
    """Short camera name for a --url: 'yt_GnOIWxtAhaw' for YouTube, else 'url1', 'url2'..."""
    m = YOUTUBE_ID_RE.search(url)
    return f"yt_{m.group(1)}" if m else f"url{n}"
MIN_STORE_QUALITY = 0.05  # a NEW person is stored only if their best photo is at least this good
MIN_STORE_FRAMES = 2  # ... and they were seen in at least this many frames (no 1-frame flukes)
MIN_NEW_FACE_PX = 40  # ... and their best face is at least this big (px). Clear CCTV: use 60.
# Smaller faces can still be DETECTED / UNSURE if they look like someone stored.


# ---------- frame sources: (image, seconds since start) ----------

def file_frames(path: Path, fps_target: float, start: float,
                end: float | None) -> tuple[Iterator[tuple[np.ndarray, float]], float]:
    """Frames of a video file, about fps_target per second. Returns (frames, their fps)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    stride = max(1, round(fps / fps_target))  # e.g. 30 fps video, 5 wanted -> every 6th
    first = int(start * fps)
    last = int(end * fps) if end else None

    def gen():
        if first:  # jump straight to --start
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        index = first - 1
        try:
            while True:
                ok, img = cap.read()
                if not ok:
                    return
                index += 1
                if last is not None and index > last:
                    return
                if (index - first) % stride == 0:
                    yield img, index / fps
        finally:
            cap.release()

    return gen(), fps / stride


def live_frames(source_url: str, stop: threading.Event) -> Iterator[tuple[np.ndarray, float]]:
    """Newest frame of a live camera each time (slow face check never builds up a delay).
    Reconnects by itself (same VideoSource as people counting)."""
    from src.sources.video_source import VideoSource

    src = VideoSource(source_url, max_width=LIVE_MAX_WIDTH, buffered=False,
                      youtube_max_height=YOUTUBE_FACE_HEIGHT)
    t0 = None
    for frame in src.frames(stop):
        t0 = frame.timestamp if t0 is None else t0
        yield frame.image, frame.timestamp - t0


# ---------- one run: frames -> faces -> tracks -> recognition -> logs ----------

# A person who is GONE from one camera longer than this, and then seen again on it, is a NEW
# visit (a new row in sightings / tracking, status DETECTED). Shorter gaps (the face tracker
# lost them for a moment, they turned away) = the SAME visit: no new row.
# Example (cam1, 24/7): Ravi 10:00:00-10:00:20 -> row 1 (NEW). Lost 2 s at 10:00:08 -> same
# visit. Back at 15:00 -> row 2 (DETECTED).
REVISIT_AFTER_S = 10.0


@dataclass
class Visit:
    """A person's latest visit on ONE camera (kept per camera run, in video seconds)."""
    status: str  # NOT_FOUND = stored as a new person on this visit, DETECTED = found in the db
    last_seen: float  # last time they were seen on this camera
    logged: bool = False  # this visit already has its sightings row + JSON line


class FaceRun:
    def __init__(self, engine: FaceEngine, matcher: FaceMatcher, logger: FaceLogger,
                 min_face_px: int, min_quality: float = MIN_STORE_QUALITY,
                 min_frames: int = MIN_STORE_FRAMES, min_new_px: int = MIN_NEW_FACE_PX,
                 early_store: bool = True, revisit_after: float = REVISIT_AFTER_S,
                 sheeters: HistorySheeters | None = None):
        self.engine, self.matcher, self.logger = engine, matcher, logger
        self.early_store = early_store  # store NEW people while still on screen
        self.revisit_after = revisit_after  # gone this long, then back = a new visit
        self.sheeters = sheeters  # people NOT allowed: red circle + alert (None / empty = off)
        self.min_face_px = min_face_px
        self.min_quality = min_quality
        self.min_frames = min_frames
        self.min_new_px = min_new_px

    def run(self, frames: Iterator[tuple[np.ndarray, float]], name: str, out_fps: float,
            save: bool = False, show: bool = False,
            on_frame: Callable[[str, np.ndarray], None] | None = None,
            stop: threading.Event | None = None) -> dict:
        """``name`` = video file name or camera id (goes into db + JSON as "video").
        show = own window (one source). on_frame = hand the drawn frame to the main thread
        instead (several sources in parallel: windows must be shown from the main thread).
        stop = set by the main thread to end this run."""
        tracker = FaceTracker(min_face_px=self.min_face_px)
        # Each person's LATEST visit on this camera. One visit = from when they appear until
        # they are gone longer than revisit_after. The tracker sometimes loses a person for a
        # moment and starts a 2nd track: that piece is the SAME visit (no 2nd row), and if
        # this visit stored them as NEW they stay NEW here (not FOUND).
        visits: dict[int, Visit] = {}
        unsure_seen: dict[int, float] = {}  # "maybe person X" -> last time seen as unsure
        clock = {"now": 0.0}  # video time of the current frame
        labels: dict[int, str] = {}  # track id -> text on screen
        sheeter_hits: dict[int, SheeterHit] = {}  # track id -> history-sheeter (red circle)
        sheeter_seen: dict[str, float] = {}  # sheeter name -> last time seen on this camera
        sheeter_alert: dict[str, int] = {}  # sheeter name -> alert row of their current visit
        stats = {"video": name, "frames": 0, "faces": 0, NOT_FOUND: 0, DETECTED: 0, UNSURE: 0,
                 "changed": 0, "ignored": 0, "sheeter_alerts": 0}
        writer = None
        t0 = time.monotonic()
        arcface0 = self.engine.embedded  # engine may be reused for several videos

        def embedding_of(track: FaceTrack) -> np.ndarray:
            """Average vector of the best 5 faces (by quality, big enough)."""
            good = [s for s in track.top(5) if s.face.size >= self.min_face_px] or track.top(1)
            return normalise(sum(s.face.embedding for s in good))

        def start_of(track: FaceTrack) -> float:
            return track.first_time if track.seen_from is None else track.seen_from

        def end_of(track: FaceTrack) -> float:
            return track.last_time if track.seen_to is None else track.seen_to

        def same_visit(face_id: int, t: float) -> bool:
            """Seen at time t: still the person's current visit on this camera?"""
            v = visits.get(face_id)
            return v is not None and t - v.last_seen <= self.revisit_after

        def new_here(face_id: int, t: float) -> bool:
            """This camera stored them as NEW on their current visit (a moment ago)."""
            return same_visit(face_id, t) and visits[face_id].status == NOT_FOUND

        def keep_visits_alive() -> None:
            """Every frame: a known person still on screen keeps their visit going, so a
            person standing 20 min in view is still ONE visit."""
            now = clock["now"]
            for tr in tracker.tracks:
                if tr.missing:
                    continue
                fid = tr.stored_id or (tr.result.face_id if tr.result is not None
                                       and tr.result.detected else 0)
                if fid and same_visit(fid, now):
                    visits[fid].last_seen = now

        def forget_old_visits() -> None:
            """24/7: drop visits that ended long ago (memory stays small)."""
            limit = clock["now"] - self.revisit_after - 60
            for fid in [f for f, v in visits.items() if v.last_seen < limit]:
                del visits[fid]
            for fid in [f for f, t in unsure_seen.items() if t < limit]:
                del unsure_seen[fid]

        def check_sheeters(img: np.ndarray) -> None:
            """Every frame: is anyone on screen a history-sheeter?
            A face is checked as soon as it has min_samples good faces (same moment as the
            early guess), and again each frame until it hits (its vector gets better).
            Once hit, the track stays red. ONE alert per visit: gone > revisit_after, then
            back = a new alert."""
            if self.sheeters is None or not len(self.sheeters):
                return
            now = clock["now"]
            for tr in tracker.tracks:
                if tr.missing or not tr.samples:
                    continue
                hit = sheeter_hits.get(tr.track_id)
                if hit is None:
                    if tracker.good(tr) < tracker.min_samples:
                        continue
                    hit = self.sheeters.check(embedding_of(tr))
                    if hit is None:
                        continue
                    sheeter_hits[tr.track_id] = hit
                best = tr.best_photo()  # clearest face of this track so far (face only)
                last = sheeter_seen.get(hit.name)  # by NAME: several list photos = 1 person
                sheeter_seen[hit.name] = now
                if last is None or now - last > self.revisit_after:
                    # new appearance on this camera: ONE alert with ONE face photo
                    fid = tr.stored_id or (tr.result.face_id if tr.result is not None else 0)
                    rec = self.sheeters.alert(hit, best.pic, tr.last_box, name, time.time(),
                                              face_id=fid, quality=best.quality,
                                              face_px=best.face.size)
                    sheeter_alert[hit.name] = rec["alert_id"]
                    stats["sheeter_alerts"] += 1
                elif hit.name in sheeter_alert:
                    # same appearance: a clearer face replaces the photo (still one photo)
                    self.sheeters.better_photo(sheeter_alert[hit.name], best.pic, best.quality,
                                               best.face.size)

        def sheeter_left(track: FaceTrack) -> None:
            """A history-sheeter's track ended: write until-time + how long they stayed."""
            hit = sheeter_hits.pop(track.track_id, None)
            if hit is not None and hit.name in sheeter_alert and track.last_wall is not None:
                self.sheeters.end_alert(sheeter_alert[hit.name], track.last_wall)

        def label_of(r) -> str:
            if r.detected and new_here(r.face_id, clock["now"]):
                return f"id {r.face_id} NEW"  # stored by this camera a moment ago
            return (f"id {r.face_id} DETECTED?" if r.detected else
                    f"id {r.face_id}? UNSURE" if r.unsure else "NOT FOUND?")

        def early_guess(track: FaceTrack) -> None:
            """A: quick guess for the live label only (nothing saved)."""
            track.decided = True
            track.result = r = self.matcher.peek(embedding_of(track))
            labels[track.track_id] = label_of(r)

        def is_junk(track: FaceTrack) -> bool:
            """Not clear enough to be stored as a NEW person (side of a head, tiny face,
            1-frame fluke). Junk can still be DETECTED / UNSURE if it matches someone stored."""
            best = track.best_photo()
            return (best.quality < self.min_quality or len(track.samples) < self.min_frames
                    or best.face.size < self.min_new_px)

        def check_open_tracks() -> None:
            """Every frame, people still on screen who are not DETECTED yet:
              clear face + nobody like them in the db -> STORE NOW (early store), label NEW.
                  Other cameras can find them from this moment (next floor, 20 s later...).
              otherwise -> look again (another camera may have stored them meanwhile):
                  only the label changes."""
            for tr in tracker.tracks:
                if (not tr.decided or tr.missing or tr.stored_id
                        or "DETECTED" in labels.get(tr.track_id, "")):
                    continue
                if not self.early_store or is_junk(tr):
                    labels[tr.track_id] = label_of(self.matcher.peek(embedding_of(tr)))
                    continue
                r = self.matcher.store_if_new(embedding_of(tr), name,
                                              quality=tr.best_photo().quality)
                if r.status == NOT_FOUND:
                    tr.stored_id, tr.stored_sim = r.face_id, r.similarity
                    visits[r.face_id] = Visit(NOT_FOUND, clock["now"])  # visit starts now
                    labels[tr.track_id] = f"id {r.face_id} NEW"
                    log.info("FACE STORED id=%d %s at %.1fs (still on screen, other cameras "
                             "can find them now)", r.face_id, name, tr.last_time)
                else:
                    labels[tr.track_id] = label_of(r)

        def finish(track: FaceTrack) -> None:
            """B: person left (or the run ended). Final decision from the best 5 faces of the
            whole visit, then photos + db + JSON. B wins if it differs from A."""
            if tracker.good(track) < 1:  # only tiny faces: too unsure, ignore
                return
            early = track.result
            best = track.best_photo()
            best_q, best_px = best.quality, best.face.size
            junk = is_junk(track)
            emb = embedding_of(track)
            start, end = start_of(track), end_of(track)
            if track.stored_id:  # stored early while on screen: add the visit's best vector
                match = self.matcher.confirm_new(track.stored_id, emb, best_q,
                                                 track.stored_sim, name, learn=not junk)
            else:
                guess = self.matcher.peek(emb)
                if guess.detected and new_here(guess.face_id, start):
                    # another piece of someone THIS camera stored as NEW on this same visit
                    # (tracker lost them for a moment) -> still NEW here, not FOUND
                    match = self.matcher.confirm_new(guess.face_id, emb, best_q,
                                                     guess.similarity, name, learn=not junk)
                else:
                    # times_seen goes up once per VISIT: not for people whose visit goes on
                    on_visit = {fid for fid in visits if same_visit(fid, start)}
                    match = self.matcher.match(emb, name, allow_new=not junk, quality=best_q,
                                               learn=not junk, counted=on_visit)
            if early is not None and early.detected and new_here(early.face_id, start):
                early = Match(NOT_FOUND, 0, early.similarity)  # its guess was "NEW here" too
            if match.face_id == 0:  # not found + junk: nothing stored, nothing logged
                stats["ignored"] += 1
                log.info("FACE IGNORED %s seen %.1f-%.1fs: best quality %.3f, face %d px, "
                         "%d frames (a NEW person needs q >= %.2f, >= %d px, >= %d frames)",
                         name, track.first_time, track.last_time, best_q, best_px,
                         len(track.samples), self.min_quality, self.min_new_px, self.min_frames)
                return
            if match.unsure:  # "maybe person X": once per visit too
                last = unsure_seen.get(match.face_id)
                unsure_seen[match.face_id] = max(end, last or end)
                if last is not None and start - last <= self.revisit_after:
                    return  # same "maybe X" moment, already logged
            else:
                v = visits.get(match.face_id)
                if v is not None and same_visit(match.face_id, start):
                    v.last_seen = max(v.last_seen, end)
                    if v.logged:
                        # SAME visit (still on camera / gone only a moment): no new row.
                        # Photo only if they still have none (saved once).
                        self.logger.update_profile(match.face_id, best, name, track.first_wall)
                        return
                    v.logged = True  # stored early on this visit: its first row is now
                else:
                    # first time on this camera, or BACK after being gone > revisit_after:
                    # a new visit = a new row (DETECTED if they are in the db)
                    visits[match.face_id] = Visit(match.status, end, logged=True)
            stats[match.status] += 1
            changed = early is not None and (early.status, early.face_id) != (
                match.status, 0 if match.status == NOT_FOUND else match.face_id)
            stats["changed"] += changed
            self.logger.log(match, track, name, early=early, changed=changed)

        try:
            for img, t in frames:
                if stop is not None and stop.is_set():
                    break
                clock["now"] = t
                faces = self.engine.detect(img)  # cheap: boxes only
                stats["frames"] += 1
                stats["faces"] += len(faces)
                # ArcFace runs inside, only for faces that can still teach us something
                for track in tracker.update(faces, img, t, embed=self.engine.embed,
                                            wall=time.time()):
                    early_guess(track)
                check_open_tracks()
                keep_visits_alive()
                check_sheeters(img)
                for track in tracker.pop_finished():
                    sheeter_left(track)
                    finish(track)
                if stats["frames"] % 500 == 0:
                    forget_old_visits()
                    limit = t - self.revisit_after - 60
                    for who in [s for s, last in sheeter_seen.items() if last < limit]:
                        del sheeter_seen[who]
                        sheeter_alert.pop(who, None)
                if save or show or on_frame:
                    drawn = _draw(img, tracker, labels, t, name, sheeter_hits)
                    if on_frame:
                        on_frame(name, drawn)
                    if save:
                        writer = writer or _writer(name, img, out_fps)
                        writer.write(drawn)
                    if show:
                        cv2.imshow("faces (q = stop)", _fit(drawn))
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            log.info("q pressed, stopping %s", name)
                            break
        except KeyboardInterrupt:
            log.info("Ctrl+C, stopping %s", name)
        finally:
            for track in tracker.close_all():  # people still visible at the end
                sheeter_left(track)
                finish(track)
            if writer:
                writer.release()
            if show:
                cv2.destroyAllWindows()
        stats["seconds"] = round(time.monotonic() - t0, 1)
        stats["arcface"] = self.engine.embedded - arcface0
        stats["arcface_skipped"] = tracker.arcface_skipped
        return stats


# ---------- drawing ----------

def _writer(name: str, img, fps: float) -> cv2.VideoWriter:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / f"faces_{Path(name).stem}.mp4"
    h, w = img.shape[:2]
    log.info("saving annotated video to %s", out)
    return cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))


def _fit(img, max_w: int = 1280):
    """Shrink big frames (1080p) so the window fits on a laptop screen."""
    h, w = img.shape[:2]
    return img if w <= max_w else cv2.resize(img, (max_w, int(h * max_w / w)))


def _draw(img, tracker: FaceTracker, labels: dict[int, str], t: float, name: str = "",
          sheeters: dict[int, SheeterHit] | None = None):
    """sheeters = track id -> history-sheeter hit: drawn as a thick RED CIRCLE + their name."""
    out = img.copy()
    cv2.putText(out, f"{name}  {t:6.1f}s  green=DETECTED  yellow=UNSURE  orange=NEW / NOT FOUND"
                     f"  grey=checking  RED=HISTORY SHEETER", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    sheeters = sheeters or {}
    for tr in tracker.tracks:
        if tr.missing:
            continue
        x1, y1, x2, y2 = tr.last_box
        hit = sheeters.get(tr.track_id)
        if hit is not None:  # history-sheeter: RED CIRCLE on the face + name
            label = f"HISTORY SHEETER: {hit.name} ({hit.similarity:.2f})"
            (cx, cy), r = red_circle(out, tr.last_box)
            cv2.putText(out, label, (max(0, cx - r), max(18, cy - r - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, RED, 2)
            continue
        label = labels.get(tr.track_id, f"t{tr.track_id} ...")
        color = ((0, 200, 0) if "DETECTED" in label else
                 (0, 255, 255) if "UNSURE" in label else
                 (0, 165, 255) if "NOT FOUND" in label or "NEW" in label else (200, 200, 200))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    if any(tr.track_id in sheeters and not tr.missing for tr in tracker.tracks):
        cv2.rectangle(out, (0, 40), (out.shape[1], 80), RED, -1)  # red banner at the top
        cv2.putText(out, "ALERT: HISTORY SHEETER ON CAMERA", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return out


# ---------- several sources at once ----------

@dataclass
class Source:
    name: str  # file name or camera id
    open: Callable[[threading.Event], tuple[Iterator[tuple[np.ndarray, float]], float]]


def run_parallel(sources: list[Source], make_run: Callable[[], FaceRun], args) -> list[dict]:
    """Every source in its own thread with its own face engine; one shared database.
    Windows are shown here, on the main thread (OpenCV needs that). q / Ctrl+C stops all."""
    stop = threading.Event()
    latest: dict[str, np.ndarray] = {}
    results: list[dict] = []

    def worker(i: int, src: Source) -> None:
        if args.stagger and stop.wait(i * args.stagger):  # start later: cam2 after N s, ...
            return
        try:
            frames, out_fps = src.open(stop)
            on_frame = (lambda name, img: latest.__setitem__(name, img)) if args.show else None
            results.append(make_run().run(frames, src.name, out_fps, args.save, False,
                                          on_frame=on_frame, stop=stop))
        except Exception:  # one broken source must not stop the others
            log.exception("source %s crashed", src.name)

    threads = [threading.Thread(target=worker, args=(i, s), name=f"face-{s.name}", daemon=True)
               for i, s in enumerate(sources)]
    for t in threads:
        t.start()
    log.info("running %d sources in parallel: %s  (q or Ctrl+C = stop all)",
             len(sources), [s.name for s in sources])
    try:
        while any(t.is_alive() for t in threads):
            if args.show:
                for name, img in list(latest.items()):
                    cv2.imshow(f"faces - {name}", _fit(img, 960))
                if cv2.waitKey(50) & 0xFF == ord("q"):
                    log.info("q pressed, stopping all")
                    stop.set()
            else:
                time.sleep(0.2)
    except KeyboardInterrupt:
        log.info("Ctrl+C, stopping all")
        stop.set()
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=60)  # each finishes: saves people still in the picture
        if args.show:
            cv2.destroyAllWindows()
    return results


# ---------- command line ----------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("videos", nargs="*", type=Path, help="video files, processed in this order")
    ap.add_argument("--camera", action="append", default=[],
                    help="camera id from config/cameras.yaml (live), e.g. cam2. Repeatable")
    ap.add_argument("--url", action="append", default=[],
                    help="any live link directly (YouTube / RTSP / http), no config needed. "
                         "Camera name = yt_<video id>. Repeatable")
    ap.add_argument("--name", action="append", default=[],
                    help="camera name for each source, in order (videos, then --camera, then "
                         "--url). E.g. face.mp4 face.mp4 --name cam1 --name cam2")
    ap.add_argument("--parallel", action="store_true",
                    help="run all videos / cameras AT THE SAME TIME (one window each)")
    ap.add_argument("--stagger", type=float, default=0.0,
                    help="parallel: start each next source this many seconds later (default 0)")
    ap.add_argument("--fps", type=float, default=5, help="video files: frames per second to check")
    ap.add_argument("--model", choices=MODELS, default="antelopev2",
                    help="face model: antelopev2 (R100, more accurate, best for clear CCTV, "
                         "default) or buffalo_l (R50, faster). Changing model: use --reset")
    ap.add_argument("--found-at", "--threshold", dest="found_at", type=float, default=None,
                    help="similarity >= this = DETECTED (default: buffalo_l 0.45, "
                         "antelopev2 0.50)")
    ap.add_argument("--new-below", type=float, default=None,
                    help="similarity < this = NEW person. In between = UNSURE, nothing "
                         "stored (default: buffalo_l 0.30, antelopev2 0.40)")
    ap.add_argument("--min-new-px", type=int, default=MIN_NEW_FACE_PX,
                    help=f"store a NEW person only if their best face is >= this many px "
                         f"(default {MIN_NEW_FACE_PX}; clear CCTV: 60)")
    ap.add_argument("--store-at-leave", action="store_true",
                    help="old way: store a NEW person only when they leave the picture. "
                         "Default: store as soon as their face is clear (other cameras can "
                         "find them at once)")
    ap.add_argument("--revisit-after", type=float, default=REVISIT_AFTER_S,
                    help=f"a person gone from a camera this many seconds, then back = a NEW "
                         f"visit (new row, DETECTED). Shorter = same visit, no new row "
                         f"(default {REVISIT_AFTER_S:g})")
    ap.add_argument("--sheeters-dir", type=Path, default=HISTORY_SHEETERS_DIR,
                    help="folder with photos of history-sheeters (people NOT allowed). "
                         "New / changed photos are turned into vectors at start "
                         "(default data/history_sheeters)")
    ap.add_argument("--sheeter-at", type=float, default=None,
                    help="similarity >= this = history-sheeter: red circle + alert "
                         "(default: same as --found-at)")
    ap.add_argument("--no-sheeters", action="store_true", help="switch history-sheeters off")
    ap.add_argument("--det-size", type=int, default=640,
                    help="face finder input size (default 640; far / small faces: 960 or 1280, "
                         "slower)")
    ap.add_argument("--min-face", type=int, default=20,
                    help="faces smaller than this (px) are not used to decide (default 20)")
    ap.add_argument("--min-quality", type=float, default=MIN_STORE_QUALITY,
                    help=f"store a NEW person only if best photo quality >= this "
                         f"(default {MIN_STORE_QUALITY})")
    ap.add_argument("--min-frames", type=int, default=MIN_STORE_FRAMES,
                    help=f"store a NEW person only if seen in >= this many frames "
                         f"(default {MIN_STORE_FRAMES})")
    ap.add_argument("--save", action="store_true", help="save annotated video to storage/output/")
    ap.add_argument("--show", action="store_true", help="show a live window (q = stop)")
    ap.add_argument("--start", type=float, default=0.0, help="video files: start at this second")
    ap.add_argument("--end", type=float, default=None, help="video files: stop at this second")
    ap.add_argument("--reset", action="store_true", help="delete storage/faces first (forget all)")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    if not args.videos and not args.camera and not args.url:
        ap.error("give video files, --camera <id> or --url <link>")

    setup_logging(args.log_level)
    if args.reset and FACES_DIR.exists():
        shutil.rmtree(FACES_DIR)
        log.info("reset: deleted %s", FACES_DIR)

    db = FaceDB(FACES_DIR / "faces.db", model=args.model)
    sources: list[Source] = []
    kinds: list[tuple[str, str]] = []  # (source text, type) for the cameras table
    for v in args.videos:
        path = from_root(v)
        kinds.append((show_path(path), "file"))
        sources.append(Source(path.name, lambda stop, p=path: file_frames(
            p, args.fps, args.start, args.end)))
    if args.camera:
        from src.config import load_config

        cfg = load_config()
        for cam_id in args.camera:
            url = cfg.camera(cam_id).resolved_source
            kinds.append((url, "live"))
            sources.append(Source(cam_id, lambda stop, u=url: (live_frames(u, stop), 2.0)))
    for n, url in enumerate(args.url, 1):
        cam_id = url_camera_id(url, n)
        kinds.append((url, "youtube" if cam_id.startswith("yt_") else "live"))
        sources.append(Source(cam_id, lambda stop, u=url: (live_frames(u, stop), 2.0)))
    if len(args.name) > len(sources):
        ap.error(f"{len(args.name)} --name given but only {len(sources)} sources")
    for src, new_name in zip(sources, args.name):  # --name cam1 --name cam2
        src.name = new_name
    seen: dict[str, int] = {}
    for src in sources:  # same file twice without --name: face.mp4, face.mp4#2
        seen[src.name] = seen.get(src.name, 0) + 1
        if seen[src.name] > 1:
            src.name = f"{src.name}#{seen[src.name]}"
    for src, (text, kind) in zip(sources, kinds):
        db.add_camera(src.name, text, kind)

    found_at, new_below = lines_for(args.model)
    found_at = found_at if args.found_at is None else args.found_at
    new_below = new_below if args.new_below is None else args.new_below
    log.info("model %s: DETECTED >= %.2f, UNSURE %.2f-%.2f, NEW < %.2f (and face >= %d px)",
             args.model, found_at, new_below, found_at, new_below, args.min_new_px)
    old = db.people_without_vectors()
    if old:
        log.warning("%d people in the db were stored with another model and can NOT be "
                    "recognised with %s (they would be stored again). Use --reset to start "
                    "fresh, or --model of the old run.", old, args.model)
    matcher = FaceMatcher(db, found_at, new_below)
    face_log = FaceLogger(FACES_DIR, db)

    def make_engine() -> FaceEngine:
        return FaceEngine(min_face_px=args.min_face, model=args.model,
                          det_size=(args.det_size, args.det_size))

    # History-sheeters: photos in data/history_sheeters/ -> vectors (only new / changed ones)
    sheeters = None
    first_engine = None
    if not args.no_sheeters:
        sheeter_at = found_at if args.sheeter_at is None else args.sheeter_at
        sheeters = HistorySheeters(db, SHEETER_ALERTS_DIR, sheeter_at)
        folder = from_root(args.sheeters_dir)
        if sheeters.needs_sync(folder):
            first_engine = make_engine()  # reused below for the run (single source)
            sheeters.sync(folder, first_engine)
        log.info("history-sheeters: %d photo(s), %d people %s (alert at similarity >= %.2f)",
                 len(sheeters), len(sheeters.names()), sheeters.names(), sheeter_at)

    def make_run(engine: FaceEngine) -> FaceRun:
        return FaceRun(engine, matcher, face_log, args.min_face, args.min_quality,
                       args.min_frames, args.min_new_px, early_store=not args.store_at_leave,
                       revisit_after=args.revisit_after, sheeters=sheeters)

    results = []
    try:
        if args.parallel or len(args.camera) + len(args.url) > 1:
            first_engine = None  # each thread gets its own engine (not shared between threads)
            results = run_parallel(sources, lambda: make_run(make_engine()), args)
        else:
            run = make_run(first_engine or make_engine())
            for src in sources:  # one after another, same engine
                log.info("--- %s --- q or Ctrl+C to stop", src.name)
                stop = threading.Event()
                try:
                    frames, out_fps = src.open(stop)
                    results.append(run.run(frames, src.name, out_fps, args.save, args.show,
                                           stop=stop))
                finally:
                    stop.set()
    finally:
        print("-" * 78)
        for r in results:
            print(f"{r['video']:<12} checked {r['frames']:>4} frames, {r['faces']:>4} faces seen, "
                  f"NOT FOUND {r[NOT_FOUND]}, DETECTED {r[DETECTED]}, UNSURE {r[UNSURE]}, "
                  f"ignored {r['ignored']}, "
                  f"early guess changed {r['changed']}  ({r['seconds']} s)")
            done = r["arcface"] + r["arcface_skipped"]
            print(f"{'':<12} ArcFace ran {r['arcface']} times, skipped {r['arcface_skipped']} "
                  f"({100 * r['arcface_skipped'] / max(done, 1):.0f}% saved)")
            if r.get("sheeter_alerts"):
                print(f"{'':<12} HISTORY-SHEETER ALERTS: {r['sheeter_alerts']}  ->  "
                      f"{SHEETER_ALERTS_DIR}")
        print(f"people in database: {db.count()}   ->  {FACES_DIR}")
        db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
