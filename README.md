# CCTV AI System — People Counting, Faces, Number Plates (ANPR)

A Python CCTV system with 4 parts. Each part is its own program with its own command:

| Part | What it does | Main command |
|---|---|---|
| **1. People counting** | Counts people crossing a line (IN / OUT), warns when a vehicle stays too long in a zone, saves snapshots | `python -m src.tools.run_count` |
| **2. Counting service** | Keeps the daily IN / OUT totals in Redis | `python -m src.tools.run_consumer` |
| **3. Face recognition + History Sheeters** | Remembers faces (NEW / DETECTED), shows a **red circle** for people on the "not allowed" list | `python -m src.tools.run_faces` |
| **4. ANPR (number plates) + Vehicle History Sheeters** | Reads number plates, saves photos + a database row per vehicle, **red alert** for wanted plates | `python -m src.anpr.run_anpr` |

Works with video files, **RTSP IP cameras**, YouTube links and webcams.

---

## Contents

1. [What you need](#1-what-you-need)
2. [Setup (one time)](#2-setup-one-time)
3. [Adding an RTSP camera](#3-adding-an-rtsp-camera)
4. [People counting](#4-people-counting)
5. [Counting service (Redis)](#5-counting-service-redis)
6. [Face recognition](#6-face-recognition)
7. [Face History Sheeters](#7-face-history-sheeters-people-not-allowed)
8. [ANPR — number plates](#8-anpr--number-plates)
9. [Vehicle History Sheeters](#9-vehicle-history-sheeters-wanted-plates)
10. [Where the results are saved](#10-where-the-results-are-saved)
11. [Reset (start fresh)](#11-reset-start-fresh)
12. [Tests](#12-tests)
13. [Problems and fixes](#13-problems-and-fixes)
14. [Folder map](#14-folder-map)

---

## 1. What you need

| Thing | Version | Why |
|---|---|---|
| Windows 10/11 (or Linux) | — | tested on Windows 11 |
| Python | **3.12** | the code runs on 3.12 |
| NVIDIA GPU + driver | any recent driver | fast AI (it also runs on CPU, just slower) |
| Git | any | to download the code |
| Docker Desktop | any | only for part 2 (Redis) |

Check Python:
```powershell
python --version        # should say Python 3.12.x
```

---

## 2. Setup (one time)

All commands are for **PowerShell**. Run them from the project folder.

### Step 1 — Download the code
```powershell
git clone https://github.com/<your-user>/<your-repo>.git
cd <your-repo>
```

### Step 2 — Make a virtual environment (a private Python just for this project)
```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```
You will see `(.venv)` at the start of the line. **Run `.venv\Scripts\activate` every time you open a new window.**

> If PowerShell says "running scripts is disabled", run this once, then try again:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

> Linux: `python3 -m venv .venv` and `source .venv/bin/activate`.

### Step 3 — Install torch for the GPU (do this BEFORE step 4)
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```
Check it sees the GPU:
```powershell
python -c "import torch; print(torch.cuda.is_available())"     # True = GPU works
```
> No NVIDIA GPU? Use `pip install torch torchvision` instead. Everything still works on CPU.

### Step 4 — Install the rest
```powershell
pip install -r requirements.txt
```

### Step 5 — Download the AI models into `models/`
Models are big, so they are not on GitHub. Download them once:
```powershell
mkdir models -Force
curl.exe -L -o models/yolo11m.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt
curl.exe -L -o models/plate_yolo11s.pt https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1s.pt
```
| File | Used by |
|---|---|
| `models/yolo11m.pt` | people counting + ANPR (finds people and vehicles) |
| `models/plate_yolo11s.pt` | ANPR (finds the number plate) |
| `models/insightface/` | faces — **downloads by itself** the first time you run `run_faces` |

The PaddleOCR models (plate reading) also download by themselves on the first ANPR run.

### Step 6 — Make the data folders and add a test video
```powershell
mkdir data, data/faces, data/history_sheeters, data/history_sheeters_vehicles -Force
```
Put your own test videos in `data/`, for example `data/demo.mp4` (people) and `data/ANPR.mp4` (cars).
Videos are not on GitHub.

### Step 7 — Check everything works
```powershell
python -m pytest -q
```
All tests should pass (Redis tests are skipped if Redis is not running).

---

## 3. Adding an RTSP camera

There are **2 config files**:

| File | Cameras for |
|---|---|
| `config/cameras.yaml` | people counting (part 1) + faces with `--camera` (part 3) |
| `config/anpr.yaml` | number plates (part 4) |

### RTSP link format
```
rtsp://USER:PASSWORD@CAMERA_IP:554/PATH
```
Common paths:

| Camera brand | Example link |
|---|---|
| Hikvision | `rtsp://admin:pass@192.168.1.20:554/Streaming/Channels/101` (main) / `102` (sub) |
| Dahua / CP Plus | `rtsp://admin:pass@192.168.1.20:554/cam/realmonitor?channel=1&subtype=0` |
| Many cheap / generic cameras | `rtsp://admin:pass@192.168.1.180:554/live/0/MAIN` |

> If the password has `@` in it, write it as `%40`. Example: password `Admin@2026` → `Admin%402026`.

### Keep the password OUT of the file (important before pushing to GitHub)
Write `${NAME}` in the YAML. The program fills it from an environment variable:
```yaml
- id: gate1
  name: Main gate
  source: rtsp://${GATE1_USER}:${GATE1_PASS}@192.168.1.20:554/Streaming/Channels/101
  enabled: true
  lines: []
```
Set the values in the **same PowerShell window** before running:
```powershell
$env:GATE1_USER="admin"
$env:GATE1_PASS="Admin%402026"
```
(These last only for this window. Set them again in a new window.)

### Test the camera link first (optional)
```powershell
python -c "import cv2; c=cv2.VideoCapture('rtsp://admin:Admin%402026@192.168.1.20:554/Streaming/Channels/101'); print('OK' if c.read()[0] else 'NO PICTURE')"
```

### Other source types
```yaml
source: data/demo.mp4                               # video file (path from the project folder)
source: https://www.youtube.com/live/XXXXXXXXXXX    # YouTube live or video
source: 0                                           # laptop webcam
```

---

## 4. People counting

### Step 1 — Draw the counting line (and zones) for a camera
```powershell
python -m src.tools.setup_camera --camera gate1
```
Keys in the window:

| Key | Does |
|---|---|
| `L` | draw a line (click start, click end, click the **IN** side) |
| `Z` | draw a zone (click the corners) |
| `BACKSPACE` | undo |
| `R` | clear all |
| `S` | save to `config/cameras.yaml` |
| `Q` | quit |

### Step 2 — Run counting
```powershell
python -m src.tools.run_count                         # all cameras with enabled: true
python -m src.tools.run_count --camera gate1          # only one camera
python -m src.tools.run_count --camera cam1 --camera gate1    # two cameras
python -m src.tools.run_count --headless --save       # no window, saves storage/output/<cam>_count.mp4
python -m src.tools.run_count --log-level DEBUG       # see why a person was not counted
```
Press `q` in the video window to stop.

**Example with a real RTSP camera:**
```powershell
$env:GATE1_USER="admin"; $env:GATE1_PASS="Admin%402026"
python -m src.tools.setup_camera --camera gate1
python -m src.tools.run_count --camera gate1
```

You will see log lines like:
```
EVENT camera=gate1 line=E1 track=7 IN
status gate1: IN=12 OUT=9 INSIDE=3 fps=14.2
```

### Step 3 — Line not counting well? Check it
```powershell
python -m src.tools.diagnose --camera cam1                      # video file
python -m src.tools.diagnose --camera gate1 --max-frames 600    # live camera needs --max-frames
```
Gives a table + a picture `storage/output/diagnose_<cam>.jpg`.

### Snapshots and zones
Switch on in `config/cameras.yaml` under a camera:
```yaml
  snapshot:
    persons: true     # photo of every person crossing a line
    vehicles: true    # photo of vehicles entering a zone
```
A zone warns when a vehicle stays longer than `loiter_seconds` (default 20). The help text at the top of `cameras.yaml` explains every option. **Restart `run_count` after changing the file.**

---

## 5. Counting service (Redis)

Keeps the daily totals (IN, OUT, INSIDE, peak). Needs Docker Desktop running.

```powershell
docker compose -f deploy/docker-compose.yml up -d     # start Redis (one time, it stays on)
python -m src.tools.run_consumer                      # window 1: the service
python -m src.tools.simulate_events --duplicates 3    # window 2: send test events
```
More options:
```powershell
python -m src.tools.run_consumer --name counter-2                       # a 2nd worker
python -m src.tools.simulate_events --count 100 --rate 10 --duplicates 3
docker compose -f deploy/docker-compose.yml down                        # stop Redis
```
> Note: `run_count` does not send to Redis yet. Today only `simulate_events` does.

---

## 6. Face recognition

Finds faces, saves each person in a database, and shows **NEW** (first time), **DETECTED** (seen before) or **UNSURE**.
The face model downloads by itself on the first run (about 300 MB).

```powershell
# a video file
python -m src.tools.run_faces data/faces/face.mp4 --show

# a camera from config/cameras.yaml
python -m src.tools.run_faces --camera gate1 --show

# an RTSP camera straight from the command line
python -m src.tools.run_faces --url "rtsp://admin:Admin%402026@192.168.1.20:554/Streaming/Channels/101" --show

# same, password from env vars
python -m src.tools.run_faces --url "rtsp://$($env:GATE1_USER):$($env:GATE1_PASS)@192.168.1.20:554/Streaming/Channels/101" --show

# 3 videos at the same time, each with a name
python -m src.tools.run_faces data/faces/clip1.mp4 data/faces/clip2.mp4 data/faces/clip3.mp4 --name cam1 --name cam2 --name cam3 --parallel --show
```

Useful options:

| Option | Does |
|---|---|
| `--show` | show the video window |
| `--save` | save the video with boxes |
| `--reset` | forget all saved people, start fresh |
| `--model buffalo_l` | faster model (default `antelopev2` = more accurate) |
| `--start 14 --end 24` | only seconds 14 to 24 of a video |
| `--fps 5` | how many frames per second to check |
| `--no-sheeters` | switch off the History Sheeters check |

### Reports
```powershell
python -m src.tools.faces_report                      # today
python -m src.tools.faces_report --date 2026-12-03
python -m src.tools.faces_report --camera cam1
python -m src.tools.faces_report --person 3 --journey   # where person 3 went
```

### Make short test clips from a link
```powershell
python -m src.tools.make_face_clips --url "https://www.youtube.com/watch?v=XXXX" --starts 5 20 40 --length 10
```

---

## 7. Face History Sheeters (people NOT allowed)

Same face recognition as part 6. People on the list get a **red circle** + an alert.

### Step 1 — Add photos
Put clear face photos in `data/history_sheeters/`:
```
data/history_sheeters/ramesh.jpg            one photo per person
data/history_sheeters/suresh/1.jpg          or a folder with many photos of one person
data/history_sheeters/suresh/2.jpg
```
The file / folder name = the person's name.

### Step 2 — Run
`run_faces` loads the list by itself:
```powershell
python -m src.tools.run_faces --camera gate1 --show
```

### Other commands
```powershell
python -m src.tools.history_sheeters sync                  # load new photos into the list now
python -m src.tools.history_sheeters list                  # show who is on the list
python -m src.tools.history_sheeters alerts                # alerts of today
python -m src.tools.history_sheeters alerts --date 2026-12-03
python -m src.tools.history_sheeters sample --count 4      # TEST: copy 4 random captured faces into the list
```

---

## 8. ANPR — number plates

For every vehicle: finds it, finds the plate, reads it with OCR, checks the Indian plate format, then saves **3 photos (vehicle, plate, scene) + 1 database row** when the vehicle leaves.
Also shows a red **NO NUMBER PLATE** warning when a vehicle is clearly seen without a plate.

### Step 1 — Add the camera in `config/anpr.yaml`
Every camera is **OFF** until you write `enabled: true`:
```yaml
cameras:
- id: gate_anpr
  name: Main gate ANPR
  source: rtsp://${ANPR_USER}:${ANPR_PASS}@192.168.1.21:554/Streaming/Channels/101
  frame_stride: 2
  enabled: true
```
> Tip: point the camera so plates are big and straight. Small or tilted plates are hard to read.

### Step 2 — Run
```powershell
$env:ANPR_USER="admin"; $env:ANPR_PASS="Admin%402026"
python -m src.anpr.run_anpr --camera gate_anpr
```
More ways to run:
```powershell
python -m src.anpr.run_anpr                              # if only one camera is enabled
python -m src.anpr.run_anpr --camera cam1 --no-show      # no window
python -m src.anpr.run_anpr --camera cam1 --save-video   # also save the video with boxes
python -m src.anpr.run_anpr --video anpr3.mp4            # any video in data/ (camera id = file name)
python -m src.anpr.run_anpr --video "https://youtu.be/XXXX"            # YouTube video (downloads once)
python -m src.anpr.run_anpr --video "https://youtu.be/XXXX" --stream   # play as a stream, no download
```
Press `q` to stop. Vehicles still on screen are saved too.

### Step 3 — See the results
```powershell
python -m src.anpr.show_db                   # all reads
python -m src.anpr.show_db --status ok       # only good plates
python -m src.anpr.show_db --camera gate_anpr
python -m src.anpr.show_db --photos          # also show photo paths
```
Status meaning:

| Status | Means |
|---|---|
| `ok` | plate read and it is a valid Indian plate |
| `partial` | something was read but not a valid plate → check by eye |
| `unreadable` | plate found but no text could be read |
| `not_found` | no plate seen on this vehicle |

> A **video file** camera is a test: its old photos and rows are cleared at every start. A **live** camera is never cleared.

---

## 9. Vehicle History Sheeters (wanted plates)

Same ANPR as part 8. A wanted plate gets a **thick red box + red banner + a scene photo + an alert row**.
One wrong letter is still a match (for plates of 6+ characters).

### Step 1 — Make the list (2 ways, use one or both)
```
data/history_sheeters_vehicles/car1.jpg      photo of the vehicle, plate clearly visible
data/history_sheeters_vehicles/plates.txt    plates typed by hand, one per line, # = comment
```
Example `plates.txt`:
```
# wanted vehicles
KA02MN1826
MH12AB1234
```

### Step 2 — Load the list
```powershell
python -m src.anpr.vehicle_sheeters sync
```
(While `run_anpr` runs, it reloads the list every 30 seconds.)

### Step 3 — Run ANPR as normal
```powershell
python -m src.anpr.run_anpr --camera gate_anpr
```

### Other commands
```powershell
python -m src.anpr.vehicle_sheeters list                     # show the wanted list
python -m src.anpr.vehicle_sheeters check KA02MN1826         # would this plate match?
python -m src.anpr.vehicle_sheeters alerts                   # all alerts
python -m src.anpr.vehicle_sheeters alerts --plate KA02MN1826
python -m src.anpr.vehicle_sheeters alerts --camera gate_anpr
```
Settings are in `config/anpr.yaml` → `settings.sheeters`.

---

## 10. Where the results are saved

Everything the programs write goes into `storage/` (not on GitHub):

| Folder / file | What |
|---|---|
| `storage/logs/` | log files |
| `storage/snapshots/` | people counting snapshots + `persons.jsonl`, `vehicles.jsonl` |
| `storage/output/` | saved videos, diagnose pictures |
| `storage/faces/faces.db` | saved people (SQLite) + face crops |
| `storage/anpr/anpr.db` | plate reads, wanted list, alerts (SQLite) |
| `storage/anpr/<camera>/with_plate/` | vehicle / plate / scene photos |
| `storage/anpr/<camera>/plate_not_found/` | vehicles with no plate seen |
| `storage/anpr/sheeter_alerts/<camera>/` | photos of wanted vehicles |

Open any `.db` file with a free viewer like **DB Browser for SQLite**.

---

## 11. Reset (start fresh)

```powershell
python -m src.tools.run_faces data/faces/face.mp4 --reset     # forget all saved faces
Remove-Item storage\anpr\* -Recurse -Force                     # delete all ANPR results
Remove-Item storage\snapshots\* -Recurse -Force                # delete counting snapshots
```

---

## 12. Tests

```powershell
python -m pytest -q                                  # all tests
python -m pytest tests/test_line_counter.py -q       # one file
```
Redis tests use Redis database 15, so they never touch real counts (database 0).

---

## 13. Problems and fixes

| Problem | Fix |
|---|---|
| `torch.cuda.is_available()` is `False` | Update the NVIDIA driver, then redo step 3 |
| `pip install insightface` fails on Windows | Install **Microsoft C++ Build Tools** ("Desktop development with C++"), then try again |
| RTSP: no picture / timeout | Check the IP with `ping 192.168.1.20`, check user / password, write `@` in the password as `%40`, try the sub stream (`102`) |
| RTSP: `${GATE1_PASS}` not filled | You did not set `$env:GATE1_PASS` in **this** window |
| YouTube: "Sign in to confirm you're not a bot" | Put a `cookies.txt` file in the project folder, or run `$env:YTDLP_COOKIES_FROM_BROWSER="firefox"` |
| Error in `cameras.yaml` / `anpr.yaml` | The files are strict: a typo in a setting name is an error. Read the message, it names the bad line |
| Redis: connection refused | Start Docker Desktop, then `docker compose -f deploy/docker-compose.yml up -d` |
| Very slow | Use `frame_stride: 2` for the camera, or the sub stream of the camera |

---

## 14. Folder map

```
config/
  cameras.yaml        people counting cameras + lines + zones + settings
  anpr.yaml           ANPR cameras + settings
  trackers/           tracker settings for ANPR
data/                 your test videos + History Sheeters photos (not on GitHub)
deploy/               docker-compose.yml + redis.conf (Redis)
models/               AI models (download, see step 5)
src/
  core/               counting logic (lines, geometry, motion)
  vision/             YOLO detector + ByteTrack tracker
  sources/            reads video files / RTSP / YouTube / webcam (auto-reconnect)
  pipeline/           one camera, many cameras, drawing
  zones/              vehicle loitering
  snapshots/          snapshot photos
  counting/           Redis counting service
  faces/              face recognition + History Sheeters
  anpr/               number plates + Vehicle History Sheeters
  tools/              command-line programs
tests/                pytest tests
storage/              everything the programs write (not on GitHub)
```
