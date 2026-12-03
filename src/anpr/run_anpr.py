"""ANPR for one camera from config/anpr.yaml:
vehicles -> plates -> OCR -> Indian rules -> 3 photos + 1 SQLite row per vehicle.

A vehicle is saved when it LEAVES (not seen for track_end_seconds), so it works on live cameras too.

Commands (from D:\\project):
    python -m src.anpr.run_anpr                    # the only enabled camera
    python -m src.anpr.run_anpr --camera cam1      # pick a camera
    python -m src.anpr.run_anpr --camera cam1 --no-show --save-video
    python -m src.anpr.run_anpr --video anpr3.mp4  # ANY video in data/, no config needed (camera id = anpr3)
    python -m src.anpr.run_anpr --video https://youtu.be/_5nGL47gNzo           # YouTube: downloaded once, then run
    python -m src.anpr.run_anpr --video https://www.youtube.com/live/XXXX --stream   # YouTube LIVE: played live
See the table:
    python -m src.anpr.show_db

Output:
    storage/anpr/<camera_id>/with_plate/<date-time>_id<N>_<kind>_vehicle.jpg | _plate.jpg | _scene.jpg
    storage/anpr/<camera_id>/plate_not_found/<date-time>_id<N>_<kind>_vehicle.jpg | _scene.jpg
    storage/anpr/anpr.db   table plate_reads
    storage/anpr/sheeter_alerts/<camera_id>/<date-time>_id<N>_<plate>_scene.jpg   wanted vehicle seen (red alert)
    storage/anpr/anpr.db   table vehicle_sheeter_alerts
Video FILE camera (simulation): its old photos + rows are cleared at start. Live cameras: never cleared.
"""

import argparse
import re
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from src.anpr import db
from src.anpr import vehicle_sheeters as vsh
from src.anpr.config import AnprCamera, AnprSettings, NoPlateAlarm, Relink, load_anpr_config
from src.anpr.plate_detector import PlateDetector, plate_score
from src.anpr.plate_rules import check_plate
from src.anpr.vehicle_detector import (VehicleDetector, colour_hist, crop_with_padding, hist_similarity,
                                       photo_score)
from src.paths import COOKIES_FILE, ROOT, STORAGE_DIR, from_root
from src.sources.video_source import VideoSource, is_youtube, redact

OUT_DIR = STORAGE_DIR / "anpr"


# ---------------- small pure helpers (tested) ----------------

def video_time(seconds: float) -> str:
    """Seconds -> position in the video. Example: 12.4 -> '00:00:12.4'."""
    return f"{int(seconds // 3600):02d}:{int(seconds % 3600 // 60):02d}:{seconds % 60:04.1f}"


def pick_best(reads: list[tuple[str, str, float, int]]) -> tuple[str, str, float, int] | None:
    """reads = [(plate_text, status, conf, shot_index)] collected over many frames of ONE vehicle. Vote:
    1) valid ('ok') texts: the text with the biggest total confidence wins (seen often + confident)
    2) else the 'partial' read with the highest confidence, longer text wins a tie
    3) else None (nothing readable)."""
    ok = [r for r in reads if r[1] == "ok"]
    if ok:
        total: dict[str, float] = defaultdict(float)
        for text, _, conf, _ in ok:
            total[text] += conf
        winner = max(total, key=lambda k: (total[k], len(k)))
        return max((r for r in ok if r[0] == winner), key=lambda r: r[2])
    partial = [r for r in reads if r[1] == "partial"]
    return max(partial, key=lambda r: (r[2], len(r[0]))) if partial else None


def accept_read(text: str, conf: float, threshold: float, min_len: int) -> bool:
    """Keep an OCR read only if it is confident enough and long enough (short reads are junk).
    Example (0.6, 6): ('KA02MN1828', 0.91) -> True.  ('KA0', 0.95) -> False.  ('KA02MN1828', 0.4) -> False."""
    return conf >= threshold and len(text) >= min_len


KIND_GROUP = {"car": "4w", "truck": "4w", "bus": "4w", "motorcycle": "2w"}  # YOLO often swaps car/truck


def predict_box(box, velocity, dt: float):
    """Where a lost vehicle should be now: last box moved by its speed (px/s) for dt seconds."""
    dx, dy = int(velocity[0] * dt), int(velocity[1] * dt)
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def relink_match(new_box, new_kind: str, new_hist, lost: list, r: Relink, similarity) -> int | None:
    """lost = [(stable_id, predicted_box, kind, hist)] of vehicles not seen this frame.
    Returns the stable id the NEW tracker id really is, or None (it is a new vehicle).
    Must match: same type group, similar width, close to where the lost one was heading, same colours."""
    nx, ny = (new_box[0] + new_box[2]) / 2, (new_box[1] + new_box[3]) / 2
    nw = max(1, new_box[2] - new_box[0])
    best, best_score = None, -1e9
    for sid, box, kind, hist in lost:
        if KIND_GROUP.get(kind) != KIND_GROUP.get(new_kind):
            continue
        w = max(1, box[2] - box[0])
        if max(w, nw) / min(w, nw) > r.max_size_ratio:
            continue
        dist = (((box[0] + box[2]) / 2 - nx) ** 2 + ((box[1] + box[3]) / 2 - ny) ** 2) ** 0.5 / max(w, nw)
        if dist > r.max_distance:
            continue
        sim = similarity(new_hist, hist)
        if sim < r.min_similarity:
            continue
        score = sim - 0.5 * dist
        if score > best_score:
            best, best_score = sid, score
    return best


def ended_tracks(last_seen: dict[int, float], now: float, timeout: float) -> list[int]:
    """Ids not seen for longer than timeout seconds = the vehicle left.
    Example: last_seen {5: 10.0, 6: 11.5}, now 12.2, timeout 2 -> [5]."""
    return [tid for tid, t in last_seen.items() if now - t > timeout]


# ---------------- no-plate alarm (pure, tested) ----------------

def overlap_part(box, others) -> float:
    """Biggest part (0..1) of `box` covered by any other box. 0 = nothing in front of it."""
    x1, y1, x2, y2 = box
    area = max(1, (x2 - x1) * (y2 - y1))
    best = 0.0
    for ox1, oy1, ox2, oy2 in others:
        iw, ih = min(x2, ox2) - max(x1, ox1), min(y2, oy2) - max(y1, oy1)
        if iw > 0 and ih > 0:
            best = max(best, iw * ih / area)
    return best


def sharpness(crop: np.ndarray) -> float:
    """Laplacian variance: blurry photo -> small number."""
    if crop.size == 0:
        return 0.0
    return float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def clear_view_problem(box, kind: str, sharp: float, others, frame_wh, a: NoPlateAlarm) -> str:
    """'' if the camera sees this vehicle clearly enough to judge 'plate or no plate', else the reason.
    Only clear frames can lead to a no-plate warning, so blur / hidden / far never cause a false alarm."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, max(1, y2 - y1)
    fw, fh = frame_wh
    if w < a.min_width:
        return "far"
    if x1 <= a.edge_margin or y1 <= a.edge_margin or x2 >= fw - a.edge_margin or y2 >= fh - a.edge_margin:
        return "cut_off"
    if w / h > a.max_aspect.get(kind, 1.8):
        return "side_view"
    if overlap_part(box, others) > a.max_overlap:
        return "blocked"
    if sharp < a.min_sharpness:
        return "blurry"
    return ""


def plate_check(plate_found: bool, clear_frames: int, hint: float, a: NoPlateAlarm) -> str:
    """has_plate   : a plate was detected
    no_plate    : seen clearly in enough frames, and not even a weak plate-like box -> WARNING
    not_checked : never seen clearly enough (hidden / blurry / far / side) or a weak plate hint -> no warning"""
    if plate_found:
        return "has_plate"
    if clear_frames >= a.clear_frames and hint <= a.max_hint:
        return "no_plate"
    return "not_checked"


def draw_no_plate(img: np.ndarray, box, label: str) -> None:
    """Red circle around the vehicle + red label."""
    x1, y1, x2, y2 = box
    center = ((x1 + x2) // 2, (y1 + y2) // 2)
    radius = int(max(x2 - x1, y2 - y1) * 0.6)
    cv2.circle(img, center, radius, (0, 0, 255), 4)
    cv2.putText(img, label, (x1, max(25, y1 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)


def draw_banner(img: np.ndarray, text: str, y: int = 0) -> None:
    """Red warning bar at the top of the frame (y = top of the bar, 50 px high)."""
    cv2.rectangle(img, (0, y), (img.shape[1], y + 50), (0, 0, 200), -1)
    cv2.putText(img, text, (15, y + 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)


def draw_sheeter(img: np.ndarray, box, label: str) -> None:
    """History sheeter vehicle: thick red box + white text on a red label."""
    x1, y1, x2, y2 = box
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 5)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    ty = max(th + 10, y1)
    cv2.rectangle(img, (x1, ty - th - 10), (x1 + tw + 10, ty), (0, 0, 255), -1)
    cv2.putText(img, label, (x1 + 5, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


# ---------------- per-vehicle memory ----------------

@dataclass
class Shot:
    """One moment of a vehicle, kept in memory until the vehicle leaves."""
    score: float
    vehicle: np.ndarray
    plate: np.ndarray | None
    scene_jpg: bytes  # full frame, compressed (small in memory)
    t: float          # seconds into the video (files) or unix time (live)
    wall: float       # unix time the frame was captured
    box: tuple | None = None  # vehicle box in the scene (for the red circle on no-plate photos)


@dataclass
class Track:
    kinds: Counter = field(default_factory=Counter)
    frames: int = 0
    last_t: float = 0.0
    best_any: Shot | None = None
    best_plates: list[Shot] = field(default_factory=list)
    clear_frames: int = 0         # frames with a clear view (close, sharp, not blocked, front/back)
    hint: float = 0.0             # highest score of any plate-like box, even a weak one
    best_clear: Shot | None = None
    alerted: bool = False
    # reads collected while the vehicle is on screen (Frigate style): (text, status, conf, index, raw)
    reads: list = field(default_factory=list)
    read_shots: list[Shot] = field(default_factory=list)  # photo for each read (same index)
    ocr_tries: int = 0
    last_ocr_frame: int = -10**9
    best_plate_score: float = 0.0
    last_raw: str = ""
    best: tuple | None = None     # current best read (shown live on the box)
    # for re-linking a lost vehicle
    last_box: tuple | None = None
    velocity: tuple = (0.0, 0.0)  # px per second
    hist: np.ndarray | None = None


def scene_with_box(frame: np.ndarray, vbox, pbox_abs, label: str) -> bytes:
    img = frame.copy()
    x1, y1, x2, y2 = vbox
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(img, label, (x1, max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    if pbox_abs:
        cv2.rectangle(img, pbox_abs[:2], pbox_abs[2:], (0, 0, 255), 2)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def rel(path) -> str:
    """Path stored in the DB: relative to D:\\project when inside it, else the full path."""
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


# ---------------- one camera ----------------

class AnprWorker:
    def __init__(self, cam: AnprCamera, s: AnprSettings, con, ocr):
        self.cam, self.s, self.con, self.ocr = cam, s, con, ocr
        self.det = VehicleDetector(str(from_root(s.vehicle_model)), conf=s.vehicle_conf, min_width=s.min_vehicle_width,
                                   tracker=str(from_root(s.tracker)), track_conf=s.track_low_conf)
        self.pdet = PlateDetector(str(from_root(s.plate_model)), conf=s.plate_conf)
        self.tracks: dict[int, Track] = {}
        self.id_map: dict[int, int] = {}  # tracker id -> stable id (re-linked vehicles keep their first id)
        self.plate_dir = OUT_DIR / cam.id / "with_plate"
        self.noplate_dir = OUT_DIR / cam.id / "plate_not_found"
        self.alarm_dir = OUT_DIR / cam.id / "no_plate_warning"
        self.counts: Counter = Counter()
        self.banner: dict[int, tuple[float, str]] = {}  # track id -> (show until t, "#12 car")
        # Vehicle History Sheeters (wanted plates)
        ss = s.sheeters
        self.watch: vsh.SheeterWatch | None = None
        if ss.enabled:
            vsh.ensure_schema(con)
            self.watch = vsh.SheeterWatch(con, ss.confirm_reads, ss.near_min_length, ss.reload_seconds,
                                          ss.realert_seconds)
            print(f"History sheeters: watching {len(self.watch.matcher)} wanted plates")
        self.sheeter_dir = OUT_DIR / "sheeter_alerts" / cam.id
        self.sheeter_banner: dict[int, tuple[float, str]] = {}  # track id -> (show until t, "AE670S (#20)")

    def reset_simulation(self) -> None:
        """Video file only: remove this camera's old photos + rows, so each test run starts clean."""
        for d in (self.plate_dir, self.noplate_dir, self.alarm_dir, self.sheeter_dir):
            d.mkdir(parents=True, exist_ok=True)
            for f in d.glob("*.jpg"):
                f.unlink()
        n = db.delete_camera_rows(self.con, self.cam.id)
        if self.watch:
            n += vsh.delete_camera_alerts(self.con, self.cam.id)
        print(f"Simulation reset: {n} old rows of {self.cam.id} removed")

    def process(self, frame: np.ndarray, t: float, wall: float) -> np.ndarray:
        """One frame in -> drawn frame out. Saves vehicles that have left."""
        clean = frame
        shown = frame.copy()  # boxes are drawn on this copy, photos are cut from the clean one
        if self.watch:
            self.watch.maybe_reload()  # clock check only; DB read every reload_seconds
        vehicles = self.det.track(clean)
        crops = [crop_with_padding(clean, v.box) for v in vehicles]
        hists = [colour_hist(c) for c in crops]
        self.stable_ids(vehicles, hists, t)
        found = self.pdet.detect_with_hint(crops)
        a = self.s.no_plate_alarm
        frame_wh = (clean.shape[1], clean.shape[0])

        for idx, (v, crop, (plate, hint)) in enumerate(zip(vehicles, crops, found)):
            tr = self.tracks.setdefault(v.track_id, Track())
            tr.frames += 1
            if tr.last_box is not None and t > tr.last_t:  # speed, for predicting where it goes if lost
                dt = t - tr.last_t
                c_old = ((tr.last_box[0] + tr.last_box[2]) / 2, (tr.last_box[1] + tr.last_box[3]) / 2)
                c_new = ((v.box[0] + v.box[2]) / 2, (v.box[1] + v.box[3]) / 2)
                vel = ((c_new[0] - c_old[0]) / dt, (c_new[1] - c_old[1]) / dt)
                tr.velocity = (0.7 * tr.velocity[0] + 0.3 * vel[0], 0.7 * tr.velocity[1] + 0.3 * vel[1])
            tr.last_box = v.box
            if hists[idx] is not None:
                tr.hist = hists[idx] if tr.hist is None else 0.8 * tr.hist + 0.2 * hists[idx]
            tr.last_t = t
            tr.kinds[v.kind] += 1
            tr.hint = max(tr.hint, hint)
            others = [o.box for j, o in enumerate(vehicles) if j != idx]
            if not clear_view_problem(v.box, v.kind, sharpness(crop), others, frame_wh, a):
                tr.clear_frames += 1
                cs = photo_score(crop)
                if tr.best_clear is None or cs > tr.best_clear.score:
                    tr.best_clear = Shot(cs, crop, None, cv2.imencode(".jpg", clean, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
                                         .tobytes(), t, wall, v.box)
            x1, y1, x2, y2 = v.box
            ox, oy = max(0, x1 - int((x2 - x1) * 0.05)), max(0, y1 - int((y2 - y1) * 0.05))  # crop corner
            label = f"#{v.track_id} {v.kind}"

            s = photo_score(crop)
            if tr.best_any is None or s > tr.best_any.score:
                tr.best_any = Shot(s, crop, None, scene_with_box(clean, v.box, None, label), t, wall)

            if plate:
                px1, py1, px2, py2 = plate.box
                pcrop = crop[py1:py2, px1:px2].copy()
                ps = plate_score(pcrop, plate.conf)
                pabs = (ox + px1, oy + py1, ox + px2, oy + py2)
                if len(tr.best_plates) < self.s.top_plates or ps > tr.best_plates[-1].score:
                    tr.best_plates.append(Shot(ps, crop, pcrop, scene_with_box(clean, v.box, pabs, label), t, wall))
                    tr.best_plates.sort(key=lambda sh: sh.score, reverse=True)
                    del tr.best_plates[self.s.top_plates:]
                n_reads = len(tr.reads)
                self.read_live(tr, ps, Shot(ps, crop, pcrop, b"", t, wall, v.box), clean, pabs, label)
                if self.watch and len(tr.reads) > n_reads:  # a new accepted read -> is it a wanted plate?
                    self.check_sheeter(v.track_id, tr, clean, v.box, pabs, t, wall)
                cv2.rectangle(shown, (ox + px1, oy + py1), (ox + px2, oy + py2), (0, 0, 255), 2)
                label += " plate"
            if tr.best:
                label += f" {tr.best[0]}"  # best plate text so far, updated when a better read arrives
            wanted = self.watch.plate_of(v.track_id) if self.watch else None
            if wanted:
                draw_sheeter(shown, v.box, f"#{v.track_id} HISTORY SHEETER {wanted}")
                self.sheeter_banner[v.track_id] = (t + self.s.sheeters.banner_seconds, f"{wanted} (#{v.track_id})")
            elif a.enabled and plate_check(bool(tr.best_plates), tr.clear_frames, tr.hint, a) == "no_plate":
                kind = tr.kinds.most_common(1)[0][0]
                draw_no_plate(shown, v.box, f"#{v.track_id} {kind} NO PLATE")
                self.banner[v.track_id] = (t + a.banner_seconds, f"#{v.track_id} {kind}")
                if not tr.alerted:
                    tr.alerted = True
                    print(f"  [{self.cam.id}] WARNING: vehicle #{v.track_id} ({kind}) has NO NUMBER PLATE")
            else:
                self.banner.pop(v.track_id, None)  # plate showed up later -> cancel the warning
                cv2.rectangle(shown, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(shown, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        y = 0
        self.sheeter_banner = {k: v for k, v in self.sheeter_banner.items() if v[0] >= t}
        if self.sheeter_banner:
            draw_banner(shown, "HISTORY SHEETER VEHICLE: " + "  ".join(v[1] for v in self.sheeter_banner.values()))
            y = 50  # no-plate banner goes under it
        self.banner = {k: v for k, v in self.banner.items() if v[0] >= t}
        if self.banner:
            draw_banner(shown, "WARNING: NO NUMBER PLATE  " + "  ".join(v[1] for v in self.banner.values()), y)

        last_seen = {tid: tr.last_t for tid, tr in self.tracks.items()}
        for tid in ended_tracks(last_seen, t, self.s.track_end_seconds):
            self.finish(tid)
        return shown

    def stable_ids(self, vehicles, hists, t: float) -> None:
        """Swap each tracker id for a STABLE id. A tracker id never seen before is first compared with
        vehicles lost in the last track_end_seconds (not finished yet); if it is the same vehicle it gets
        that vehicle's id back, so one car = one id = one row."""
        visible = {self.id_map[v.track_id] for v in vehicles if v.track_id in self.id_map}
        for v, hist in zip(vehicles, hists):
            raw = v.track_id
            if raw not in self.id_map:
                sid = None
                if self.s.relink.enabled:
                    lost = [(k, predict_box(tr.last_box, tr.velocity, t - tr.last_t), tr.kinds.most_common(1)[0][0],
                             tr.hist) for k, tr in self.tracks.items() if k not in visible and tr.last_box is not None]
                    sid = relink_match(v.box, v.kind, hist, lost, self.s.relink, hist_similarity)
                    if sid is not None:
                        print(f"  [{self.cam.id}] tracker id {raw} is vehicle #{sid} again (re-linked)")
                self.id_map[raw] = sid if sid is not None else raw
            v.track_id = self.id_map[raw]
            visible.add(v.track_id)

    def read_live(self, tr: Track, ps: float, shot: Shot, frame, pabs, label: str) -> None:
        """OCR the plate now (not only when the vehicle leaves), at most every ocr_every_frames frames and
        ocr_max_reads times, and only for plate photos nearly as good as the best one so far.
        Reads under recognition_threshold or shorter than min_plate_length are dropped. tr.best is
        updated whenever a better read arrives."""
        s = self.s
        tr.best_plate_score = max(tr.best_plate_score, ps)
        if (tr.ocr_tries >= s.ocr_max_reads or tr.frames - tr.last_ocr_frame < s.ocr_every_frames
                or ps < 0.7 * tr.best_plate_score):
            return
        tr.ocr_tries += 1
        tr.last_ocr_frame = tr.frames
        self.add_read(tr, shot, lambda: scene_with_box(frame, shot.box, pabs, label))

    def add_read(self, tr: Track, shot: Shot, make_scene=None) -> None:
        raw, conf = self.ocr.read(shot.plate)
        text, status = check_plate(raw)
        tr.last_raw = raw or tr.last_raw
        if not accept_read(text, conf, self.s.recognition_threshold, self.s.min_plate_length):
            return
        if make_scene is not None:
            shot.scene_jpg = make_scene()
        tr.reads.append((text, status, conf, len(tr.read_shots), raw))
        tr.read_shots.append(shot)
        tr.best = pick_best([r[:4] for r in tr.reads])

    def check_sheeter(self, tid: int, tr: Track, frame: np.ndarray, vbox, pabs, t: float, wall: float) -> None:
        """Newest read of this vehicle vs the wanted list. On the confirming read (once per vehicle):
        scene snapshot with a red box -> storage/anpr/sheeter_alerts/<camera>/ + one row in vehicle_sheeter_alerts."""
        text, _, conf, _, _ = tr.reads[-1]
        hit = self.watch.on_read(tid, text, t)
        if hit is None:
            return
        m = hit.match
        how = "exact match" if m.diff == 0 else f"near match ({m.diff} diff)"
        need = self.s.sheeters.confirm_reads
        state = "ALERT" if hit.alert else ("already alerted" if self.watch.plate_of(tid) else f"{hit.hits}/{need}")
        print(f"  [{self.cam.id}] read #{tid} '{text}' -> {how} {m.plate}   {state}")
        if not hit.alert:
            return

        img = frame.copy()
        draw_sheeter(img, vbox, f"#{tid} HISTORY SHEETER {m.plate}")
        if pabs:
            cv2.rectangle(img, pabs[:2], pabs[2:], (0, 0, 255), 2)
        stamp = datetime.fromtimestamp(wall)
        self.sheeter_dir.mkdir(parents=True, exist_ok=True)
        path = self.sheeter_dir / f"{stamp:%Y%m%d-%H%M%S}_id{tid}_{m.plate}_scene.jpg"
        cv2.imwrite(str(path), img)
        when = video_time(t) if self.cam.is_file else None
        photo = self.watch.photos.get(m.plate)  # list photo file name, None = typed plate
        row_id = vsh.insert_alert(self.con, {
            "camera_id": self.cam.id, "camera_name": self.cam.name, "track_id": tid,
            "vehicle_type": tr.kinds.most_common(1)[0][0], "wanted_plate": m.plate, "read_text": m.read,
            "diff": m.diff, "ocr_conf": round(conf, 3), "list_photo": rel(vsh.LIST_DIR / photo) if photo else None,
            "captured_at": f"{stamp:%Y-%m-%d %H:%M:%S}", "video_time": when, "scene_photo": rel(path),
            "name": vsh.list_name(photo, m.plate), "similarity": vsh.similarity(m.plate, m.diff)})
        self.watch.opened(m.plate, row_id, t, stamp)
        self.counts["SHEETER_ALERT"] += 1
        print(f"  [{self.cam.id}] ALERT! History sheeter vehicle {m.plate}  track #{tid}  "
              f"at {when or f'{stamp:%Y-%m-%d %H:%M:%S}'}")
        print(f"          snapshot: {rel(path)}")

    def finish(self, tid: int) -> None:
        """Vehicle left: OCR its best plate photos, apply rules, save photos + one DB row."""
        tr = self.tracks.pop(tid)
        if self.watch:
            self.watch.leave(tid, tr.last_t)  # fills until + duration_sec on its alert row
        for raw_id in [k for k, v in self.id_map.items() if v == tid]:
            del self.id_map[raw_id]
        if tr.frames < self.s.min_frames or tr.best_any is None:
            self.counts["flicker"] += 1
            return
        kind = tr.kinds.most_common(1)[0][0]  # the type YOLO said most often
        row = {"camera_id": self.cam.id, "camera_name": self.cam.name, "source": self.cam.source,
               "track_id": tid, "vehicle_type": kind}

        if tr.best_plates:
            if not tr.reads:  # no live read passed the filters: last try on the best plate photos
                for sh in tr.best_plates:
                    self.add_read(tr, sh)
            best = pick_best([r[:4] for r in tr.reads])
            if best:
                text, status, conf, i = best
                raw = tr.reads[i][4]
                sh = tr.read_shots[i]
            else:  # plate seen, but no read was confident / long enough
                text, status, conf, raw = "", "unreadable", 0.0, tr.last_raw
                sh = tr.best_plates[0]
            folder = self.plate_dir
            row.update(plate_text=text, raw_text=raw, ocr_conf=round(conf, 3), status=status)
        else:
            sh, folder = tr.best_any, self.noplate_dir
            row.update(plate_text="", raw_text="", ocr_conf=None, status="not_found")

        check = plate_check(bool(tr.best_plates), tr.clear_frames, tr.hint, self.s.no_plate_alarm)
        if not self.s.no_plate_alarm.enabled and check == "no_plate":
            check = "not_checked"
        row.update(plate_check=check, clear_frames=tr.clear_frames, plate_hint=round(tr.hint, 3))
        scene_jpg = sh.scene_jpg
        if check == "no_plate":  # photo from a clear frame, with the red circle drawn on it
            sh, folder = tr.best_clear, self.alarm_dir
            img = cv2.imdecode(np.frombuffer(sh.scene_jpg, np.uint8), cv2.IMREAD_COLOR)
            draw_no_plate(img, sh.box, f"#{tid} {kind} NO PLATE")
            scene_jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()

        stamp = datetime.fromtimestamp(sh.wall)
        same = None  # same plate saved moments ago = same car that got a new id -> one row, not two
        if row["status"] == "ok" and self.s.merge_same_plate_seconds > 0:
            since = stamp - timedelta(seconds=self.s.merge_same_plate_seconds)
            same = db.find_recent_plate(self.con, self.cam.id, row["plate_text"], f"{since:%Y-%m-%d %H:%M:%S}")
            if same is not None and (same["ocr_conf"] or 0) >= row["ocr_conf"]:
                self.counts["merged"] += 1
                print(f"  [{self.cam.id}] #{tid:<3} {row['plate_text']} = same car as row {same['id']} (kept old, better read)")
                return

        folder.mkdir(parents=True, exist_ok=True)
        name = f"{stamp:%Y%m%d-%H%M%S}_id{tid}_{kind}"
        cv2.imwrite(str(folder / f"{name}_vehicle.jpg"), sh.vehicle)
        (folder / f"{name}_scene.jpg").write_bytes(scene_jpg)
        row.update(vehicle_photo=rel(folder / f"{name}_vehicle.jpg"), scene_photo=rel(folder / f"{name}_scene.jpg"))
        if sh.plate is not None:
            cv2.imwrite(str(folder / f"{name}_plate.jpg"), sh.plate)
            row["plate_photo"] = rel(folder / f"{name}_plate.jpg")
        row["captured_at"] = f"{stamp:%Y-%m-%d %H:%M:%S}"
        row["video_time"] = video_time(sh.t) if self.cam.is_file else None

        if same is not None:
            db.update_read(self.con, same["id"], row)
            self.counts["merged"] += 1
            print(f"  [{self.cam.id}] #{tid:<3} {row['plate_text']} = same car as row {same['id']} (updated, better read)")
            return
        db.insert_read(self.con, row)
        self.counts[row["status"]] += 1
        if check == "no_plate":
            self.counts["NO_PLATE_WARNING"] += 1
        print(f"  [{self.cam.id}] #{tid:<3} {kind:<10} {row['plate_text'] or '-':<11} {row['status']:<10} "
              f"{check:<11} clear={tr.clear_frames:<3} hint={tr.hint:.2f}  "
              f"{row['video_time'] or row['captured_at']}  raw='{row['raw_text']}'")

    def finish_all(self) -> None:
        for tid in list(self.tracks):
            self.finish(tid)


YOUTUBE_ID_RE = re.compile(r"(?:v=|/live/|youtu\.be/|/shorts/)([\w-]{11})")


def youtube_id(url: str) -> str | None:
    """'https://youtu.be/_5nGL47gNzo' -> '_5nGL47gNzo'.  Not a YouTube link -> None."""
    m = YOUTUBE_ID_RE.search(url) if is_youtube(url) else None
    return m.group(1) if m else None


def download_youtube(url: str, vid: str) -> Path:
    """Download a YouTube video ONCE to data/yt_<id>.mp4 (<= 1080p, plates need pixels). Next time: reused."""
    out = ROOT / "data" / f"yt_{vid}.mp4"
    if out.exists():
        print(f"Using downloaded copy: {out}")
        return out
    import yt_dlp  # only needed for YouTube

    print(f"Downloading {url} -> {out} (only the first time)...")
    opts = {"format": "bestvideo[height<=1080][ext=mp4]/best[height<=1080][ext=mp4]/best",
            "outtmpl": str(out), "quiet": False}
    if COOKIES_FILE.exists():
        opts["cookiefile"] = str(COOKIES_FILE)
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    return out


def camera_for_video(video: str, stream: bool = False) -> AnprCamera:
    """Test any video WITHOUT touching anpr.yaml.
    - file name / path   'anpr3.mp4'                  -> camera id 'anpr3'
    - YouTube link       'https://youtu.be/_5nGL47gNzo' -> downloaded once, camera id 'yt__5nGL47gNzo'
      (stream=True: play the link directly instead, for YouTube LIVE streams)
    - rtsp:// or other link                            -> played live, camera id 'link'"""
    if "://" in video:
        vid = youtube_id(video)
        if vid and not stream:
            video = str(download_youtube(video, vid))
        else:
            cam_id = f"yt_{vid}" if vid else "link"
            return AnprCamera(id=cam_id, name=f"Link {redact(video)}", source=video, enabled=True)
    path = Path(video)
    if not path.is_absolute():
        path = from_root(video) if from_root(video).exists() else ROOT / "data" / path.name
    if not path.exists():
        raise SystemExit(f"Video not found: {video}  (put it in {ROOT / 'data'})")
    cam_id = re.sub(r"[^A-Za-z0-9_-]", "_", path.stem)
    return AnprCamera(id=cam_id, name=f"Video {path.name}", source=str(path), enabled=True)


def choose_camera(cfg, camera_id: str | None) -> AnprCamera:
    if camera_id:
        cam = cfg.camera(camera_id)
        if not cam.enabled:
            raise SystemExit(f"Camera {cam.id} is OFF. Set  enabled: true  for it in config/anpr.yaml")
        return cam
    on = cfg.enabled_cameras
    if len(on) == 1:
        return on[0]
    if not on:
        raise SystemExit("No camera is ON in config/anpr.yaml (set enabled: true)")
    raise SystemExit(f"Several cameras are ON {[c.id for c in on]}. Pick one: --camera <id>")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", help="camera id from config/anpr.yaml (e.g. cam1)")
    ap.add_argument("--video", help="any video file or YouTube/rtsp link, no config needed "
                                    "(e.g. anpr3.mp4  or  https://youtu.be/_5nGL47gNzo)")
    ap.add_argument("--stream", action="store_true",
                    help="with a YouTube --video link: play it live instead of downloading (for LIVE streams)")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--save-video", action="store_true", help="also save the video with boxes")
    args = ap.parse_args()

    cfg = load_anpr_config()
    cam = camera_for_video(args.video, args.stream) if args.video else choose_camera(cfg, args.camera)
    s = cfg.settings
    src = VideoSource(cam.resolved_source, max_width=s.max_width, frame_stride=cam.frame_stride,
                      youtube_max_height=1080)  # plates need pixels
    print(f"Camera {cam.id} '{cam.name}'  source: {redact(cam.source)}  ({'video file' if cam.is_file else 'live'})")

    print("Loading models (vehicle, plate, OCR)...")
    from src.anpr.plate_ocr import PlateOCR  # loaded here: paddle is slow to import (tests skip it)
    con = db.connect()
    worker = AnprWorker(cam, s, con, PlateOCR())
    if cam.is_file:
        worker.reset_simulation()

    stop = threading.Event()
    writer = None
    try:
        for fr in src.frames(stop):
            # Time used to decide "vehicle left": video seconds for files, real time for live.
            t = (fr.index - 1) * cam.frame_stride / (src.fps or 25.0) if cam.is_file else fr.timestamp
            shown = worker.process(fr.image, t, fr.timestamp)
            if args.save_video:
                if writer is None:
                    h, w = shown.shape[:2]
                    writer = cv2.VideoWriter(str(OUT_DIR / cam.id / f"{cam.id}_annotated.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), (src.fps or 25.0) / cam.frame_stride, (w, h))
                writer.write(shown)
            if not args.no_show:
                cv2.imshow(f"ANPR {cam.id} (q = quit)", shown)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        print("Stopped (Ctrl+C)")
    finally:
        stop.set()
        worker.finish_all()  # vehicles still on screen are saved too
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        con.close()

    print("Saved: " + "  ".join(f"{k}={v}" for k, v in sorted(worker.counts.items())))
    print(f"Photos:   {OUT_DIR / cam.id}")
    print(f"Database: {db.DB_FILE}   (see it: python -m src.anpr.show_db)")


if __name__ == "__main__":
    main()
