# 03 — People counting (core of the project)

## The chain for every frame

```
VideoSource ─► YoloDetector ─► person ByteTrack ─► MotionFilter ─► LineCrossingCounter(s) ─► CrossingEvent ─► on_event (log)
                   │                                                                              └► SnapshotTaker.crossing (doc 05)
                   └─ vehicles (only if camera has zones) ─► vehicle ByteTrack ─► LoiterZone(s) (doc 04)
                                                                               └► vehicle MotionFilter ─► SnapshotTaker.update (doc 05)
```
Example: person ID 7 is on the OUT side in frame 119 and on the IN side in frame 120, and has moved more than 30 px → `EVENT camera=cam1 line=E1 track=7 IN`.

## `src/core/types.py` — plain data (no OpenCV / ML)
- `Detection(x1,y1,x2,y2,conf,cls=0)` + `.center`
- `Track(track_id, x, y, box, cls=0)` — **(x, y) = count point.** Set by `counting.count_point` in cameras.yaml: `center` = box centre (code default), `bottom` = feet (bottom middle). The user asked for this option on 2026-12-02, and cameras.yaml uses `bottom`. It applies to PEOPLE only; the vehicle tracker (zones/loitering) always uses the centre.
- `CrossingEvent(camera_id, line_id, track_id, direction "in"/"out", frame_no, timestamp)`
- `EventHandler = Callable[[CrossingEvent], None]`
- Class numbers: 0 person, 2 car, 3 motorbike, 5 bus, 7 truck.

## `src/core/geometry.py` — maths
- `side_of_line(p,a,b)` = cross product: > 0 on one side, < 0 on the other.
- `distance_to_line` = |side| / length.
- `projection_t` = where p falls along A→B (0 = A, 1 = B; outside 0..1 = beyond the ends).
- `point_in_polygon` = ray casting (used by zones + snapshots).

## `src/vision/detector.py` — `YoloDetector`
- The only file that imports YOLO. `PERSON_CLASS = 0`, `VEHICLE_CLASSES = {2: car, 3: motorbike, 5: bus, 7: truck}`.
- `YoloDetector(model_path, conf, imgsz, device, classes)`; `detect(frame) -> list[Detection]`.
- Warm-up: runs once on a black 1280x720 image in `__init__` (the first predict took ~5 s).
- Create one per camera thread (YOLO is not thread-safe).
- `Detector` is a Protocol → tests use fakes.

## `src/vision/tracker.py` — `ByteTrackTracker`
- Uses Ultralytics' `BYTETracker` (supervision dropped ByteTrack; Norfair was REMOVED, ByteTrack is the only tracker).
- `_Boxes` = the small "results" object that BYTETracker reads (conf, xywh, cls).
- Two stages: strong boxes (> 0.4) first, then weak ones (0.1–0.4) only keep existing IDs alive → that is why `detector.conf = 0.1`.
- Output rows `[x1,y1,x2,y2,track_id,score,cls,idx]` → `Track` with the count point: `ByteTrackTracker(count_point="center"|"bottom")`, `make_tracker(cfg.tracker, count_point)`. `camera_worker` passes `counting_for(camera).count_point` to the person tracker only.
- `make_tracker(cfg.tracker)`. IDs are per instance = per camera.

## `src/core/motion.py` — `MotionFilter(min_move_px=30, forget_after_frames=300)`
- Remembers where each ID was first seen. Once it moves ≥ 30 px away → "moving" for the rest of its life.
- `update(tracks, frame_no) -> set of moving IDs`. 0 = check off.
- Purpose: posters / poles / mannequins never count. Still tracks are drawn thin and grey with the word "still".
- Cleans old IDs every 100 frames.

## `src/core/line_counter.py` — `LineCrossingCounter`
`__init__(a, b, in_point, role, min_distance_px, cooldown_frames, line_id, camera_id, forget_after_frames=300)`
- `in_sign` = which side `in_point` is on.
- Per-ID dicts: `last_side`, `last_event_frame`, `last_seen_frame`; totals `count_in`, `count_out`; `.inside = max(0, in - out)`.

`_check` rules, in order:
1. `projection_t` not in 0..1 → ignore (walking past the end of the line).
2. distance < `min_distance_px` → ignore (jitter band; the side is NOT updated).
3. Save the new side. First sighting or same side → no event.
4. Not in `moving_ids` → ignore (but the side is still remembered, so a person who starts walking near the line is not missed).
5. Within `cooldown_frames` of the last event of this ID → ignore.
6. direction = "in" if side == in_sign else "out". `entry_only` drops OUT, `exit_only` drops IN.
7. count +1, return a `CrossingEvent`.
Every 100 frames, IDs not seen for 300 frames are forgotten (memory stays flat 24/7).

## `src/pipeline/camera_worker.py` — `CameraWorker` = ONE camera
- Owns its own source, detector, person tracker, vehicle tracker (only if `camera.zones`), counters, zones, snapshots, 2 MotionFilters (people, vehicles).
- Counters / zones / snapshots are built on the FIRST frame (they need the pixel size: 0..1 × w/h).
- `process(frame) -> FrameResult(frame, tracks, events, loiter_events, moving_ids, vehicles, snapshots)` (also used directly by `diagnose`).
- `_emit` wraps `on_event` in try/except (a bad handler never stops counting). The default `on_event = log_event` → **log only**.
- `_zone_clock`: live → frame timestamp; file → `index * frame_stride / fps` (video time, so loiter seconds are right even if processing is slow).
- `line_snapshot(line)`: camera `persons` off → nothing; line `snapshot` None → {in, out}.
- `_video_link`: live YouTube → `video_time_url`; file → `video_time "HH:MM:SS"` + `video_seconds`.
- `run(stop)`: live → restart after 5 s (`RESTART_DELAY_S`) on any error; file → stop.
- `_render`: draws zones, vehicles, lines (yellow flash for 8 frames after an event), tracks, count panel, zone panel, warning banner; optional `cv2.VideoWriter` mp4.
- `latest_frame()` (with a lock), `totals()`, `summary()` text.
- `_make_detector(cfg, with_vehicles)` adds the vehicle classes only when needed.

## `src/pipeline/runner.py` — `run_cameras(cfg, cameras, display, save_dir, on_event)`
- One daemon thread per camera (`cam-<id>`), one shared `stop` Event.
- The main thread shows the windows (`count - cam1`) — OpenCV needs that. `q` or Ctrl+C stops all.
- Prints a status line every 30 s. Save path: `save_dir/<cam>_count.mp4`.

## `src/pipeline/overlay.py` — drawing only
`draw_line_shape` / `draw_line` (red line, yellow on flash, cyan IN arrow), `draw_tracks` (colour per ID, green centre dot; still = grey),
`draw_counts` (top-left panel: one row per line + TOTAL IN/OUT + INSIDE; returns its bottom y), `colour_for(id)`, `ipt`.
Shared with `setup_camera` so lines look the same in both.

## Tools
- `src/tools/run_count.py` — `--camera` (repeat), `--headless`, `--save` (→ `storage/output/<cam>_count.mp4`), `--config`, `--log-level`. Prints the final per-line and per-zone totals.
- `src/tools/setup_camera.py` — grabs one frame and shows the lines/zones already saved. Keys: `L` line mode (click A, B, IN side),
  `Z` zone mode (click corners, ENTER or click near corner 1 to close), BACKSPACE undo (or reopen the last shape), `R` clear all, `S` save, `Q` quit.
  New ids = next free E1/E2.., Z1/Z2... A reopened shape keeps its old settings (role, snapshot...). Points saved rounded to 4 decimals.
- `src/tools/diagnose.py` — runs the real `CameraWorker` (render off), prints a table per line:
  `ID pts moved raw-flip in-range min-dist counted`, and saves `storage/output/diagnose_<cam>.jpg`
  with every path drawn + the ± min_distance band. A live source needs `--max-frames`. Zones are not in diagnose yet.

## Known facts from testing
- demo.mp4 store video: IN 0 / OUT 2 is correct after `min_distance_px` 8 → 25.
- cam2 misses were found to be tracker ID breaks near the line (old ID ends, new ID starts on the other side), NOT counter bugs.
  An "inherit the side from a nearby vanished track" fix was proposed; the user said to skip it.
- yolo11m at imgsz 1280 ≈ 10 fps (yolov8n ≈ 59, yolo11s ≈ 31) on the RTX 3050.
