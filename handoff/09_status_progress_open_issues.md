# 09 — Status, progress, open issues (as of 2026-11-30)

## People counting task list (from the project guide)
| # | Task | Status |
|---|---|---|
| 1 | Line count verified | ✅ (demo store video IN 0 / OUT 2 after min_distance_px 8→25) |
| 2 | ByteTrack | ✅ the only tracker (Norfair removed). detector.conf 0.1, new_track_thresh 0.4 |
| 3 | Redis M0 | ✅ |
| 4 | Counting service M1 | ✅ `src/counting/` + run_consumer + simulate_events |
| 5 | API + live page | ⬜ not started |
| 6 | Zones | ✅ changed to VEHICLE LOITERING (`src/zones/`). Left: zones in `diagnose` |
| 7 | Video → Redis publisher (run_count sends events) | ⬜ not started |
| 8 | Safety | ⬜ |
| 9 | Real CCTV pilot | ⬜ |

Extra work done (asked for by the user):
- Motion check (`src/core/motion.py`, `min_move_px: 30`), per-line IN/OUT panel.
- Snapshots: persons on lines (IN/OUT), vehicles in zones (types + red/blue), vote over 5 frames, only moving vehicles,
  split logs `persons.jsonl` / `vehicles.jsonl`, `SnapshotSwitch` per camera (default off), help comment written on top of cameras.yaml.
- YouTube live as a camera (buffered mode + 6 s playback clock), cookies support.
- One setup tool `setup_camera` (replaced the old setup_line / setup_zone).

## Production restructure (approved 6 steps, 2026-11-28) — PAUSED
1. `src/paths.py` + `storage/` — CODE CHANGED, **tests not run by Claude after the change**
2. daily log file in storage/logs — ⬜
3. snapshots in per-day folders — ⬜
4. slim camera_worker (move snapshot setup to `src/snapshots/setup.py`) — ⬜
5. move PDF / index.html → docs/, old `output/` + `snapshots/` → `storage/` — ⬜
6. update README + debug table — ⬜
It was paused when the user switched to the face module.

## Face module (done, tested by the user)
Templates (≤ 5 per person), 2 thresholds + UNSURE, antelopev2 default, lines per model, `--min-new-px`, cameras table,
sightings with camera / start / end / duration / bbox, templates.model, faces_report (`--date/--person/--journey`),
`--url`, `--name`, early store, `new_here` fix, times_seen once per VISIT (24/7 fix: gone > --revisit-after 10 s then back = new row), unclear faces never add vectors.
Skipped on purpose: FAISS, ByteTrack for faces, genderage, re-ID, FastAPI.

## Open issues / known problems
- **Not connected:** run_count → Redis (task 7).
- **cam2 live fps drop:** a stream's fps drops from 6 → 0.2 after ~1 min with GPU 0% (waiting, not working). Cause not found. (It was seen on stream UemFRPrl1hk; cam2 is now Q71sLS8h9a4.)
- **cam2 line misses** = tracker ID breaks near the line; a fix was proposed (inherit the side from a nearby vanished track), but the user said to skip it.
- yolo11m at 1280 ≈ 10 fps < the 15 fps needed at stride 2 → live buffered mode drops frames.
- Vans are sometimes saved as "truck" (YOLO has no van class).
- The face tracker can swap two people (greedy centre-gap matching).
- `requirements.txt` is missing insightface / onnxruntime.
- `README.md` is out of date: it mentions `core/zones.py` (deleted) and `output/` (now `storage/output`).
- Old folders `D:\project\output\` and `D:\project\snapshots\` (with the old `events.jsonl`) are still there; the user did not answer whether to delete them.

## Last thing said
After the snapshot and face work, the user said they have "one more task next" for people counting (not yet given).
At the start of a new session: give a short recap from this file, then ask what to do next.
