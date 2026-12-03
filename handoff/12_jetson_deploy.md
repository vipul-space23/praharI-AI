# 12 — Jetson server deployment (in progress)

Last updated: 2026-12-03. Read `00_START_HERE.md` first, then this file.

## Goal (user's own words, simplified)

- The **Jetson is the real server**: all AI modules (people counting + lines/polygons, faces + history
  sheeters, ANPR) run there 24/7, connected to the switch + NVR + CCTV cameras.
- The **laptop is for development only**: the user sets up cameras (draws lines/polygons) with CLI
  commands like `python -m src.tools.setup_camera --camera live1`, then **pushes the config** to the Jetson,
  and the Jetson applies it to that camera **automatically**.
- **No frontend for users** (the user is not making one). End users only **view** — exact form still OPEN
  (A = live video in browser, B = results only, C = both, D = other).
- **Metrics DB (CHANGED 2026-12-03 — replaces the Grafana/Prometheus idea, which is CANCELLED):**
  NO Grafana, NO monitoring tools, NO frontend/dashboard. Instead our own **local DB on the Jetson** (SQLite)
  that records performance/resource metrics for every run, so the user can compare setups, e.g.:
  cam1 with ALL services / only 2 services / 1 service. The DB stays on the Jetson; the user reads it from the
  laptop (copy/query over SSH). One row per camera + service (+ samples over time). Proposed columns
  (to confirm in that phase): time, run id, camera id, camera name, which services were running together,
  service (count / faces / anpr / history sheeters), model name(s) (antelopev2, YOLO models — will change
  later), model accuracy, FPS, inference ms, CPU %, RAM, GPU %, GPU/shared memory, temperature, power,
  frames processed / dropped, detections. Note: true "accuracy" needs labelled test data — decide with user
  (fixed benchmark number per model vs. live average confidence).
- **Redis is OUT of scope** ("not made"). Do not plan around `run_consumer` / counting service / `deploy/`.

## Hardware / access (checked 2026-12-03)

| Item | Value |
|---|---|
| Board | NVIDIA Jetson **Orin Nano Super** Engineering Reference Developer Kit |
| L4T | R39.2.1 (aarch64), Ubuntu 24.04, kernel variant oot |
| Python on host | 3.12.3 |
| RAM / swap | 7.3 GB / 8 GB |
| Disk | 233 GB NVMe (`/dev/nvme0n1p1`), ~187 GB free |
| GPU driver | 595.78, `nvidia-smi` says **CUDA 13.2** (GPU %/memory show N/A — normal on Jetson) |
| Host CUDA | **none**: no `nvidia-jetpack` package, no `/usr/local/cuda` → CUDA comes inside Docker images |
| Docker (Jetson) | 29.1.3; runtimes `io.containerd.runc.v2 nvidia runc`; default `runc` → AI services need `runtime: nvidia` |
| NVIDIA container toolkit | 1.19.1 |
| Power mode | `15W` (mode 0) → switch to full power (MAXN SUPER) later |
| Hostname | `nxgwarrior` |
| Login | `ssh devadmin@192.168.1.2` (password typed each time; **no** `jetson` SSH alias set up; password never saved in docs) |
| `devadmin` in docker group | yes (`docker ps` works without sudo) |
| Laptop | Docker Desktop 29.2.1, Docker Compose v5.1.0 |
| Camera for tests | `live1` in `config/cameras.yaml`: RTSP `192.168.1.180:554/live/0/MAIN`, line E1, zone Z1. Jetson pings it (~1 ms). |
| Network laptop→Jetson | slow (~1 MB/s, laptop probably on Wi-Fi). Big copies can break. |

## Decisions

1. **Docker on the Jetson** (not plain venv), because the GPU torch comes ready inside NVIDIA's image
   and the same setup can be copied to other sites. Fallback = plain `.venv` + systemd if no image matches R39.
2. Build the image **on the Jetson** (ARM), not on the laptop.
3. `docker compose` with one service (box) per module: `count`, `faces`, `anpr`; `restart: always`;
   `runtime: nvidia`. Shared host folders (not baked into image): `config/`, `models/`, `storage/`, `data/`.
4. Jetson gets its own `requirements-jetson.txt` (no torch — the laptop's `requirements.txt` has x86 cu130 torch).
5. Monitoring = **own metrics DB (SQLite) on the Jetson**, read from the laptop. Grafana/Prometheus/exporters
   CANCELLED. Needs code changes in the services → plan + ask the user first. (`jtop` only as a manual check.)
7. Build image on the Jetson now; "build once on laptop/registry, all Jetsons pull" = later, for many sites.
6. Later: camera passwords out of `cameras.yaml` via `${LIVE1_USER}` / `${LIVE1_PASS}` + `.env` on the Jetson.

## Phases

| Phase | What | Status |
|---|---|---|
| 1 | SSH login + checks (Docker, GPU runtime, CUDA, power) | ✅ done (no key/alias — user types password) |
| 2 | Copy project to Jetson `~/project` (all except `researcch`, `deploy`, `.venv`) | ✅ done (1.7 GB) |
| 3 | Build AI image, run people counting on **live1** (real camera, not demo.mp4) | 🔄 in progress |
| 4 | Add faces + ANPR services, `.env` for passwords, auto-restart | |
| 5 | Metrics DB on Jetson: design table/columns with user (camera, services running, model, accuracy, CPU/RAM/GPU…) | |
| 6 | Services write metrics into the DB; read it from the laptop (CLI/SSH). No frontend. | |
| 7 | Push camera config from laptop CLI + Jetson auto-reload | |
| 8 | View-only access for users (form still OPEN) | |

### Phase 3 tasks

| Task | What | Status |
|---|---|---|
| 3.0 | Jetson can reach camera: `ping` ✅; port 554 check result not yet seen | 🔄 |
| 3.1 | `sudo usermod -aG docker devadmin` → `docker ps` without sudo | ✅ |
| 3.2 | Pull `nvcr.io/nvidia/pytorch:26.09-py3`, test `torch.cuda.is_available()` | 🔄 commands given to user |
| 3.3 | Write `Dockerfile`, `requirements-jetson.txt`, `.dockerignore` in `D:\project` | |
| 3.4 | Copy to Jetson, build, run `python -m src.tools.run_count --camera live1 --headless --save` → counts in log + `storage/output/live1_count.mp4` + FPS | |

## Research result for task 3.2 (2026-12-03, web, not yet tested on the device)

- R39.2.x = **JetPack 7.2**, first JetPack 7 for Orin. JetPack 7 is **SBSA**, so standard arm64 NGC images run on Orin.
- **Chosen image:** `nvcr.io/nvidia/pytorch:26.09-py3` (NVIDIA Jetson AI Lab runs it on Orin Nano + JP 7.2).
  Size not confirmed (guess 8–10 GB). Prints a "no compute capability 8.7" warning → harmless (sm_80 code runs on Orin).
- Run flags: `--runtime nvidia --ipc=host` (or `--shm-size=8g` instead of `--ipc=host`).
- **Fallback:** Ubuntu 24.04 arm64 + `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132`.
- **Avoid:** JetPack 6 / CUDA 12.6 images (`dustynv/...`, `ultralytics:*-jetpack6`) — fail on the 13.2 driver.
- `onnxruntime-gpu` (faces): wheel 1.24.0 cp312 at `--index-url https://pypi.jetson-ai-lab.io/sbsa/cu130`.
- ⚠️ `paddlepaddle-gpu` (ANPR OCR): **no aarch64 CUDA 13 wheel found** → phase 4 choice: PaddleOCR on CPU, or
  convert OCR models to ONNX + onnxruntime-gpu. Decide with the user.
- Skip TensorRT export inside the container for now (version mismatch reported).
- Inside the image use `opencv-python-headless`; pin numpy if numpy 2 clashes with OpenCV.

## Useful commands (with meaning)

```
ssh devadmin@192.168.1.2                         # log in to the Jetson
docker ps                                        # list running boxes
sudo nvpmodel -q                                 # show power mode
nvidia-smi                                       # GPU driver + CUDA version
```

Copy the project (laptop PowerShell, from D:\project):
```
tar -czf $env:TEMP\project.tgz --exclude=./researcch --exclude=./deploy --exclude=./.venv --exclude=__pycache__ .
scp $env:TEMP\project.tgz devadmin@192.168.1.2:~/
ssh devadmin@192.168.1.2 "tar -xzf ~/project.tgz -C ~/project && rm ~/project.tgz"
```
If a big upload breaks: `sftp -o ServerAliveInterval=30 devadmin@192.168.1.2` then
`reput C:\Users\Vipul\AppData\Local\Temp\project.tgz project.tgz` (resumes). Test a zip: `gzip -t file.tgz`.

## Headless run commands (already exist in the code)

```
python -m src.tools.run_count --camera live1 --headless --save
python -m src.tools.run_faces --camera live1            # no --show
python -m src.anpr.run_anpr --camera live1 --no-show
```

## How the user wants to work here

- Plan per phase/task, wait for approval, one small task at a time.
- **The user runs every command** (SSH, Docker, copies). Claude gives commands only.
- **Every command gets a short one-line meaning** (and key flags explained), plus an example of the expected output.
- Simple short words. No extras without asking.
