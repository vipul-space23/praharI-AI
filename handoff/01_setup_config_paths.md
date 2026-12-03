# 01 — Setup, config, paths, tests

## Install / run basics

```
cd D:\project
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                      # all tests
```

- `requirements.txt` (2026-12-03): names only, no versions — torch, torchvision, ultralytics,
  opencv-python, numpy, insightface, onnxruntime-gpu, paddlepaddle, paddleocr, pydantic, PyYAML,
  tzdata, yt-dlp, redis, pytest. GPU torch is installed first from the cu130 index (README step 3).
- GitHub prep (2026-12-03): `.gitignore` + full `README.md` written. Models, videos, storage/,
  .env, cookies.txt, face/vehicle photos and researcch/ are ignored.
- `pytest.ini`: `pythonpath = .`, `testpaths = tests`, skips `.venv data output models ...`.
- Redis for the counting service: `docker compose -f deploy/docker-compose.yml up -d`
  (`deploy/redis.conf` = AOF on). The tests use Redis **db 15**; real counts use **db 0**.

## `src/paths.py` — every folder in one place

```
ROOT         = D:\project   (found from the file's own location, so it works from any folder)
CONFIG_FILE  = ROOT/config/cameras.yaml
COOKIES_FILE = ROOT/cookies.txt
STORAGE_DIR  = ROOT/storage
LOGS_DIR     = storage/logs
SNAPSHOTS_DIR= storage/snapshots
OUTPUT_DIR   = storage/output     (annotated videos, diagnose images)
FACES_DIR    = storage/faces      (faces.db, faces.jsonl, crops/)
```
- `from_root(path)`: an absolute path stays as it is; a relative path is taken from ROOT.
- `is_file_source(s)`: True if there is no `://` and it is not a number (a webcam index).

## `src/config.py` — reads `config/cameras.yaml` into pydantic models

All models use `extra="forbid"` (class `_Strict`) → **a typo in the YAML is an error**, never ignored.
Points are **0..1 fractions** of the frame (`NormPoint`), checked by validators.

| Model | Fields (default) |
|---|---|
| `AppConfig` | `max_width` 1280, `snapshot_dir` "storage/snapshots", `detector`, `tracker`, `counting`, `site`, `redis`, `cameras` (list, required) |
| `DetectorConfig` | `model` "models/yolov8n.pt", `conf` 0.1 (low on purpose for ByteTrack), `imgsz` 1280, `device` None (auto / "cpu" / "0") |
| `TrackerConfig` (ByteTrack) | `track_high_thresh` 0.4, `track_low_thresh` 0.1, `new_track_thresh` 0.4, `track_buffer` 30, `match_thresh` 0.8, `fuse_score` True |
| `CountingConfig` | `min_distance_px` 8.0, `cooldown_frames` 10, `min_move_px` 30.0 (0 = off) |
| `SiteConfig` | `id` "site1", `timezone` "Asia/Kolkata" (checked with ZoneInfo) |
| `RedisConfig` | `url` redis://127.0.0.1:6379/0, `stream` "pc:events", `group` "counter", `stream_maxlen` 100000, `keep_days` 35 |
| `CameraConfig` | `id`, `name`, `source` (file / rtsp / https / webcam number), `enabled` True, `frame_stride` 1, `snapshot: SnapshotSwitch`, `lines`, `zones`, `counting` (None = use the global one) |
| `SnapshotSwitch` | `persons` False, `vehicles` False (new cameras = OFF) |
| `LineConfig` | `id` "E1", `a`, `b`, `in_point` (any point on the IN side), `role` both / entry_only / exit_only, `counts_toward_total` True, `snapshot` None (= IN+OUT) / [in] / [out] / [] (off) |
| `ZoneConfig` | `id` "Z1", `points` (≥3 corners), `loiter_seconds` 20, `grace_seconds` 3, `snapshot` list of targets like `[truck, bus, red car]` (checked by `parse_target`) |

Checks: no duplicate camera ids, no duplicate line ids, no duplicate zone ids per camera.

Helpers:
- `CameraConfig.resolved_source` → fills `${ENV_VAR}` (keeps passwords out of the file) + makes relative file paths absolute from ROOT.
- `AppConfig.camera(id)`, `.enabled_cameras`, `.counting_for(camera)`, `.snapshot_path`.
- `load_config()`, `load_raw()`.
- `write_config(raw)` → checks first (never writes a broken file), then writes `CONFIG_HELP`
  (the comment block about snapshots) at the top + the YAML. **Saving drops all other comments.**
- `save_shapes(camera_id, lines, zones)` → replaces ALL lines and zones of one camera (used by `setup_camera`).

## Current `config/cameras.yaml` (2026-11-30)

- detector: `models/yolo11m.pt`, conf 0.1, imgsz 1280. counting: `min_distance_px: 25.0` (changed from 8 to remove a fake shelf box), cooldown 10, min_move 30.
- **cam1** "Demo video" → `data/demo.mp4`. snapshots off/off. Line E1. Zones Z1 (snapshot `[truck, bus, red car, blue car]`), Z2, Z3.
- **cam2** YouTube live `https://www.youtube.com/live/Q71sLS8h9a4`, `frame_stride: 2`, persons snapshots ON, line E1, zones Z1, Z2 (snapshot `[]`).
- The user changes this file often → always re-read it.

Adding an RTSP camera:
```yaml
- id: gate1
  source: rtsp://${GATE1_USER}:${GATE1_PASS}@192.168.1.20:554/Streaming/Channels/101
  lines: []
```
```
$env:GATE1_USER="admin"; $env:GATE1_PASS="..."
python -m src.tools.setup_camera --camera gate1
```

## Tests (`tests/`)

`test_camera_worker, test_config, test_consumer, test_events, test_faces, test_geometry,
test_line_counter, test_loitering, test_motion, test_rules, test_setup_camera, test_snapshots,
test_store, test_tracker, test_video_source` + `conftest.py`.
(`tests/crops/` = old face pictures left over from test runs.)
