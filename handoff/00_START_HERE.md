# START HERE — Project handoff (read this first in every new session)

Last updated: 2026-11-30. Written from the real code in `D:\project\src` (every file was read).

**Rule for a new session:** read this file, then ONLY the doc for the part you will work on.
Open the real code only for the files you will change. When code changes, update the doc too.

## What this project is

A CCTV video system, written in Python, with 3 programs:

| # | Program | What it does | Start command | Doc |
|---|---|---|---|---|
| 1 | People counting (`run_count`) | Counts people crossing lines IN / OUT, warns about vehicles loitering in zones, saves snapshots | `python -m src.tools.run_count` | 03, 04, 05 |
| 2 | Counting service (`run_consumer`) | Reads count events from a Redis Stream and keeps the daily totals in Redis | `python -m src.tools.run_consumer` | 06 |
| 3 | Face recognition (`run_faces`) | Finds faces, remembers people in SQLite, says NEW / DETECTED / UNSURE | `python -m src.tools.run_faces data/faces/face.mp4` | 07 |

⚠️ **Programs 1 and 2 are NOT connected yet.** `run_count` only writes crossings to the log
(`log_event` in `src/pipeline/camera_worker.py`). Nothing sends video events to Redis yet
(that is "task 7"). Only `simulate_events` sends to Redis today.

## Docs in this folder

| File | About |
|---|---|
| `00_START_HERE.md` | this file: overview, rules, folder map |
| `01_setup_config_paths.md` | folders, `cameras.yaml`, `config.py`, `paths.py`, models, install, tests |
| `02_video_sources.md` | `src/sources/video_source.py`: files, RTSP, webcam, YouTube |
| `03_people_counting.md` | detector, tracker, motion check, line counter, camera worker, runner, drawing, setup + diagnose tools |
| `04_zones_vehicle_loitering.md` | `src/zones/`: vehicles staying too long in a zone |
| `05_snapshots.md` | `src/snapshots/`: pictures + JSON lines for crossings and vehicles |
| `06_counting_service_redis.md` | `src/counting/`: Redis Stream, consumer, Lua script, daily counts |
| `07_face_recognition.md` | `src/faces/` + `run_faces.py` + `faces_report.py` |
| `08_commands_cheatsheet.md` | every command with its flags |
| `09_status_progress_open_issues.md` | task list, what is done, what is open, known problems |
| `10_history_sheeters.md` | faces: people NOT allowed → red circle + alerts (`data/history_sheeters/`) |
| `11_anpr.md` | `src/anpr/`: number plates — vehicle + plate detection, one best photo per vehicle (`storage/anpr/`) |
| `12_jetson_deploy.md` | **IN PROGRESS:** moving everything to the Jetson Orin Nano server (Docker), monitoring on laptop, phases + status |

## Folder map (D:\project)

```
D:\project
  config/cameras.yaml     every camera + lines + zones + all settings
  data/                   test videos (demo.mp4, cam2_test.mp4, faces/face.mp4, clip1..3.mp4 ...)
  models/                 yolov8n.pt, yolo11s.pt, yolo11m.pt (in use), insightface/ (antelopev2, buffalo_l)
  deploy/                 docker-compose.yml + redis.conf (Redis with AOF)
  src/                    ALL ACTIVE CODE (see below)
  tests/                  pytest tests (Redis tests use db 15)
  storage/                everything the app writes (logs, snapshots, output, faces)
  output/, snapshots/     OLD output folders from before storage/ (not moved yet)
  researcch/              OLD archive — NEVER touch
  cookies.txt             optional YouTube cookies
  README.md               partly out of date (see doc 09)

src/
  config.py  paths.py  logging_setup.py
  core/       pure logic: types, geometry, line_counter, motion
  vision/     YOLO detector, ByteTrack tracker
  sources/    video_source (files / live / YouTube)
  pipeline/   camera_worker (1 camera), runner (many cameras), overlay (drawing)
  zones/      loitering (vehicle timer), draw
  snapshots/  capture, targets, color
  counting/   Redis service: events, publisher, consumer, rules, store, update_counts.lua, connection
  faces/      engine, quality, tracker, matcher, db, logger
  tools/      command-line programs (run_count, setup_camera, diagnose, run_consumer,
              simulate_events, run_faces, faces_report, make_face_clips)
```

## How the user wants to work (important)

- **Simple words.** Short sentences + an example + the command to run, at every step.
- **Plan first, small steps.** For each milestone: show the plan, wait for approval, then do one task + its tests.
- **No git commits.** (The folder is not a git repo.)
- **People counting: no extras.** Only what is asked. Ask before adding anything.
- **Work only in `D:\project\src`** (and config/tests/handoff). Never touch `D:\project\researcch`.
- **Faces module:** the user runs the tests and runs themselves. Do not run face tests or face runs unless asked.
- The user often renames videos in `data/`, redraws lines, and changes YouTube links in `cameras.yaml`
  themselves → re-read `config/cameras.yaml` before assuming what is in it.

## Hardware / environment

- Windows 11, PowerShell, Python 3.12 venv in `D:\project\.venv`.
- GPU: RTX 3050 Laptop 4 GB. torch 2.14.1+cu130.
- Run everything from `D:\project` as modules: `python -m src.tools.<name>`.
