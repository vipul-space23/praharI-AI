# 05 — Snapshots (`src/snapshots/`)

A picture + one JSON line when:
- a **person crosses a line** (camera `snapshot.persons: true`)
- a **chosen vehicle enters a zone** (camera `snapshot.vehicles: true`)
Both switches are OFF by default (new cameras are OFF).

## Config
```yaml
snapshot:
  persons: true
  vehicles: false
lines:
- id: E1
  snapshot: [in, out]     # not set = IN+OUT, [in] only IN, [out] only OUT, [] = this line off
zones:
- id: Z1
  snapshot: [truck, bus, car, motorbike, red car, blue car]
```
Output folder = `AppConfig.snapshot_dir` = `storage/snapshots` (relative to ROOT):
```
storage/snapshots/persons/in/<cam>_<line>_in_YYYYMMDD-HHMMSS_id7.jpg
storage/snapshots/persons/out/...
storage/snapshots/persons.jsonl
storage/snapshots/vehicles/<cam>_<zone>_<red-car>_YYYYMMDD-HHMMSS_id12.jpg
storage/snapshots/vehicles.jsonl
```
(Old `D:\project\snapshots\` with `events.jsonl` = history from before the split / before `storage/`.)

## `targets.py`
`parse_target("red car") -> Target(cls=2, color="red", label="red car")`. Names: car 2, motorbike 3, bus 5, truck 7.
Colours: red, blue. Anything else → ValueError (so `ZoneConfig` refuses bad words). "person" is NOT a zone target.

## `color.py` — `vehicle_color(image, box) -> "red" | "blue" | None`
The middle half of the box → HSV. Colourful pixels = saturation ≥ 90 and value ≥ 50.
Red = hue ≤ 10 or ≥ 170; blue = 100..130. A colour wins if its share is ≥ 25% (`MIN_SHARE`). Can be wrong at night.

## `capture.py` — `SnapshotTaker`
Built by `CameraWorker._build_snapshots` (returns None if nothing is wanted).
`SnapshotTaker(camera_id, zones: [SnapshotZone(id, polygon_px, targets)], out_dir, video_url, timezone, video_link, min_frames=5, lines={line_id: {"in","out"}}, camera_name)`

People — `crossing(image, frame_index, event, track)`:
- called by the worker at the exact moment the line counter counts → picture = count.
- saves only if the event's direction is in that line's set.

Vehicles — `update(image, ts, frame_index, tracks)`:
- the worker passes only MOVING vehicles (vehicle MotionFilter, 30 px) → a red post box YOLO calls "car" is never saved.
- `_vote`: YOLO's class flips (car, car, truck...), so a track counts only after 5 frames, using the class seen MOST often.
- each (zone, track id) is saved ONCE (`_done`).
- the colour is checked every frame while inside, so a half-hidden car can be saved later when it is clear.

`_write`: draws a yellow box + label, `cv2.imwrite` (errors are logged; a full disk never stops counting), then appends JSON with a global lock (all cameras share the files):
```json
{"type": "line", "time": "2026-11-27T10:15:32+05:30", "camera": "cam2", "camera_name": "...",
 "object": "person", "line": "E1", "direction": "in", "track_id": 7,
 "image": "D:/project/storage/snapshots/persons/in/...jpg",
 "video_url": "<source as written in yaml, ${ENV} kept hidden>",
 "video_time": "00:01:23", "video_seconds": 83}          // file
 // live YouTube instead: "video_time_url": "https://www.youtube.com/watch?v=..&t=123s" (or null if stream > 12 h old)
```
Zone lines: `"type": "zone", "zone": "Z1", "object": "red car"`.

## Verified
demo.mp4: 5 pictures = IN 2 / OUT 3. Live trucks dropped from 22 → 7 per 2 min after the motion check + vote. Vans are still sometimes "truck" (YOLO has no van class).
