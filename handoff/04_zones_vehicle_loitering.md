# 04 — Zones = vehicle loitering (`src/zones/`)

Zones are **for vehicles only** (car, motorbike, bus, truck). There is no people counting in zones —
the old people-zone code (`core/zones.py`, `ZoneEvent`) was deleted. (The README still mentions it — out of date.)

## When vehicles are watched
`CameraWorker.watch_vehicles = bool(camera.zones)`. Only then:
- the detector also looks for classes 2, 3, 5, 7
- a SEPARATE vehicle ByteTrack is made (so vehicle IDs never mix with people IDs)

## `src/zones/loitering.py` — `LoiterZone`
`LoiterZone(polygon_px, zone_id, camera_id, loiter_seconds=20, grace_seconds=3, handover_px=60)`

- "Inside" = the box centre is in the polygon (`point_in_polygon`).
- `stays: dict[track_id, _Stay(since, last_inside, pos, cls, warned)]`.
- `update(vehicles, timestamp) -> list[LoiterEvent]`:
  1. Each vehicle inside: get its stay, or `_take_over` (a vehicle NOT seen this frame, within 60 px → its stay moves to this new ID, so the timer is not restarted when the tracker gives a parked car a new ID), or start a new stay.
  2. Inside ≥ `loiter_seconds` and not warned → one `"start"` event (once per stay).
  3. Not seen inside for more than `grace_seconds` → stay deleted; `"end"` event if it had warned (with the total seconds).
  - A short hide (a bus drives in front) ≤ 3 s does NOT reset the timer.
- `LoiterEvent(camera_id, zone_id, track_id, cls, kind "start"/"end", seconds, timestamp)`.
- Views for drawing: `timers()` (seconds for vehicles seen now), `vehicles_inside`, `loitering` (warned count), `alarm`.
- Time: the worker passes `_zone_clock` (video time for files, real time for live).

Log lines (in `camera_worker.log_loiter_event`):
```
WARNING Z1  camera=cam1  truck 12 loitering 20s
LOITER END Z1  camera=cam1  truck 12 left after 45s
```
Loiter events only go to the log + the screen (no Redis, no file).

## `src/zones/draw.py` — drawing only
- `draw_zone_shape` light fill (only the zone's bounding box is blended) + outline + label. `ZONE_COLOURS` (same order in setup_camera).
- `draw_zone`: RED + "WARNING Z1" while `alarm`.
- `draw_vehicles`: only vehicles inside a zone, label `"car 12s"`, red + thicker once over the limit.
- `draw_warning_banner`: red bar at the top "WARNING  Z1 Z2".
- `draw_zone_panel`: rows under the line counts, "Z1  vehicles 2  loitering 1".

## Config (per zone, in cameras.yaml)
```yaml
zones:
- id: Z1
  points: [[0.06, 0.23], [0.31, 0.10], [0.40, 0.41], [0.14, 0.62]]
  loiter_seconds: 20.0
  grace_seconds: 3.0
  snapshot: [truck, bus, red car, blue car]   # pictures, see doc 05
```
Draw with `python -m src.tools.setup_camera --camera cam1` → `Z`.

Verified on `data/cam2_test.mp4` → `output/cam2_zone_test.mp4` (2026-11-27).
