# 11 — ANPR (number plate) module — `src/anpr/` + `config/anpr.yaml`

Started 2026-12-01. Separate from people counting (`cameras.yaml`) and faces.
Note: the user writes "no plate" meaning **number plate**.

## Flow (one camera)
```
VideoSource (file / RTSP / YouTube / webcam, auto-reconnect)
 -> YOLO11 vehicles + ByteTrack ids            (vehicle_detector.py)
 -> plate box inside each vehicle crop          (plate_detector.py + looks_like_plate shape check)
 -> per vehicle in memory: best photo overall + top 3 plate photos (+ full scene as JPEG bytes)
 -> vehicle not seen for track_end_seconds (2 s) = it LEFT:
      OCR the 3 plate photos (PaddleOCR)        (plate_ocr.py)
      clean + fix + check Indian format         (plate_rules.py)
      vote -> final plate                       (pick_best)
      save 3 photos + 1 SQLite row              (db.py)
```
Works on live cameras (no "end of video" needed). At the end / q / Ctrl+C the remaining vehicles are saved too.

## Config: `config/anpr.yaml` (own file, so run_count does not pick these cameras)
```yaml
settings:  vehicle_model, plate_model, vehicle_conf 0.4, plate_conf 0.4, min_vehicle_width 80,
           min_frames 8, track_end_seconds 2.0, top_plates 3, max_width 1920
cameras:
- id: cam1                     # simulation now
  name: Gate simulation (ANPR test video)
  source: data/ANPR.mp4
  enabled: true                # every camera is OFF by default
# real: source: rtsp://${CAM2_USER}:${CAM2_PASS}@ip:554/...   (password from env vars)
```
Pydantic, `extra="forbid"` (typo = error), duplicate ids rejected. `src/anpr/config.py`.

## Files
| File | What it does |
|---|---|
| `config.py` | loads anpr.yaml: `AnprSettings`, `AnprCamera` (`enabled` False default, `frame_stride`, `resolved_source`, `is_file`), `AnprConfig.camera(id)`, `.enabled_cameras` |
| `vehicle_detector.py` | YOLO11 `models/yolo11m.pt` + ByteTrack. car/motorcycle/bus/truck. `crop_with_padding`, `photo_score` (size x sharpness) |
| `plate_detector.py` | `models/plate_yolo11s.pt` (HF `morsetechlab/yolov11-license-plate-detection`, `license-plate-finetune-v1s.pt`, AGPL-3.0). `looks_like_plate`: ≥ 40 px, w/h 1..6, ≤ 60% of vehicle width. `plate_score` = width x sharpness x conf |
| `plate_ocr.py` | PaddleOCR 3.7 / paddle 3.3.1 CPU. Two-line plates joined top first. Upscale to 48 px high |
| `plate_rules.py` | `clean_text`, `fix_by_position` (O↔0 I↔1 B↔8 S↔5 Z↔2 G↔6 ...), `is_valid` (standard, BH, state codes), `check_plate` → ok/partial/unreadable |
| `db.py` | SQLite `storage/anpr/anpr.db` (WAL), table `plate_reads`. Old layout (has `video_file`) → clear "delete the DB" message |
| `run_anpr.py` | `AnprWorker` per camera: `process(frame)`, `finish(track)`, `finish_all()`. `choose_camera`, `ended_tracks`, `pick_best`, `video_time` |
| `show_db.py` | prints the table: `--status`, `--camera`, `--photos` |
| `plate_matcher.py` | `PlateMatcher`: wanted plates in memory. Exact = set lookup; near (1 char wrong/missing/extra) = "one char removed" index + `within_one_edit` check. 2 plates equally near → no match |
| `vehicle_sheeters.py` | Vehicle History Sheeters: list sync (photos → plate model + OCR), `SheeterWatch` (votes per track, alert once, reload list every 30 s), alert table + tracking view, CLI `sync / list / check / alerts` |
| tests | `test_anpr_vehicle.py`, `test_anpr_plate.py`, `test_anpr_rules_db.py` — 30 pure tests (no models, no paddle) |

## Table `plate_reads`
`id, camera_id, camera_name, source, track_id, vehicle_type, plate_text, raw_text, ocr_conf, status,
captured_at, video_time, vehicle_photo, plate_photo, scene_photo`
- status: `ok` (valid Indian plate) / `partial` (read, not valid → review) / `unreadable` (plate box, no text) / `not_found` (no plate seen)
- `source` = as written in anpr.yaml (keeps `${VARS}`, so no passwords in the DB)
- `captured_at` = real time of the best photo (for a video file = processing time). `video_time` only for files.
- vehicle_type = the type YOLO said most often for that id.

## Output
```
storage/anpr/<camera_id>/with_plate/<YYYYmmdd-HHMMSS>_id<N>_<kind>_vehicle.jpg | _plate.jpg | _scene.jpg
storage/anpr/<camera_id>/plate_not_found/<...>_vehicle.jpg | _scene.jpg
storage/anpr/<camera_id>/<camera_id>_annotated.mp4     (only --save-video)
storage/anpr/anpr.db
```
Video-file camera = simulation: its photos + rows are cleared at start. Live camera: never cleared.

## Commands
```
python -m src.anpr.run_anpr                     # the only enabled camera
python -m src.anpr.run_anpr --camera cam1 [--no-show] [--save-video]
python -m src.anpr.show_db [--status ok] [--camera cam1] [--photos]
python -m src.anpr.run_anpr --video anpr3.mp4     # any video in data/, camera id = file name
python -m src.anpr.vehicle_sheeters sync          # wanted list: photos/plates.txt -> DB
python -m src.anpr.vehicle_sheeters list | check AE67OS | alerts [--plate AE670S] [--camera anpr3]
Remove-Item D:\project\storage\anpr\* -Recurse -Force      # full reset (user runs it)
```

## Vehicle History Sheeters (wanted plates → red alert) — done 2026-12-02
Same idea as the faces History Sheeters (`10_history_sheeters.md`), but matched by **plate text** instead of face.
```
data/history_sheeters_vehicles/car1.jpg ...   full vehicle photos, plate clearly visible
data/history_sheeters_vehicles/plates.txt     optional: plates typed by hand, one per line, '#' = comment
  -> python -m src.anpr.vehicle_sheeters sync   (plate model + OCR on new/changed photos only)
  -> table vehicle_sheeters (plate_text, raw_text, ocr_conf, status, added_by photo/typed, photo, photo_mtime)
run_anpr: every NEW accepted live OCR read -> SheeterWatch.on_read(track id, text)
  -> PlateMatcher (in memory, no DB per read) -> votes per track id
  -> confirm_reads (2) reads matched the same wanted plate -> ALERT once for that track id:
       thick red box + "HISTORY SHEETER <plate>" label + red top banner (no-plate banner goes under it)
       scene snapshot  storage/anpr/sheeter_alerts/<camera_id>/<YYYYmmdd-HHMMSS>_id<N>_<plate>_scene.jpg
       row in vehicle_sheeter_alerts
  -> vehicle leaves (finish) -> SheeterWatch.leave() writes until_at + duration_sec on that row
```
- **Tracking view `vehicle_sheeter_tracking`** (open anpr.db in any SQLite viewer):
  `name | camera | timestamp | until | duration_sec | similarity | quality | snapshot | list_photo | plate | track_id`
  - name = list photo name without extension (car2), or the plate if typed. plate = the plate from the LIST.
  - similarity = 1 − diff/len (1.0 exact, 0.833 = 1 char off in 6). quality = OCR confidence of the confirming read.
  - until/duration = last time seen after the alert (video seconds for files). Empty = still in view / crashed.
- Same plate gets a NEW track id within `realert_seconds` (60) on the same camera = same visit: red on screen,
  no 2nd snapshot/row, the first row's until/duration is extended.
- List reloaded from DB every `reload_seconds` (30): photos synced while running are picked up.
- Video-file reset also clears that camera's alert rows + `sheeter_alerts/<camera_id>/*.jpg`.
- Foreign plates (anpr3.mp4) are `partial`, not `ok` — still matched (matching ignores status).
- Only live reads trigger alerts (not the last-chance OCR in `finish`). A car read clearly only once won't alert
  with confirm_reads 2.
- Settings: `settings.sheeters` in anpr.yaml — `enabled, confirm_reads 2, near_min_length 6, reload_seconds 30,
  realert_seconds 60, banner_seconds 6`.
- Tests: `tests/test_plate_matcher.py`, `tests/test_vehicle_sheeters.py` (fake OCR + fake clock, no models).
- Result on anpr3.mp4 (2026-12-02): 5 list cars (car1..car5 from storage/anpr/anpr3/with_plate) → 5 alerts, user confirmed working.

## ⚠️ Paddle on Windows
- `import torch` before `import paddle` (else `WinError 127 shm.dll`) — top of `plate_ocr.py`.
- `enable_mkldnn=False` (else `ConvertPirAttribute2RuntimeAttribute` error).
- `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True` set in code.
- `cv2.Laplacian(gray, cv2.CV_64F)` — `np.float64` does NOT work there.

## Result on ANPR.mp4 (cam1, 2026-12-01)
40 vehicles (15 flicker ids dropped): ok 2 (KA02MN1826 @00:08.7, KA02MM9091 @00:21.4), partial 1 (XA02NH7256, real KA02MH7256),
unreadable 1 (fake plate), not_found 36.

## Open / next
- Task C: parked motorcycles in rows → plates small/tilted → mostly not_found.
- Same vehicle → several ids when the camera moves/cuts. Could merge by plate text.
- OCR letter-for-letter mistakes (X/K, N/M) can't be fixed by position rules.
- One process per camera for now (`--camera`). Many cameras in one process = later.
- Not done from the big plan: IN/OUT direction line, PostgreSQL. (Watchlist + near-match = Vehicle History Sheeters, done.)
