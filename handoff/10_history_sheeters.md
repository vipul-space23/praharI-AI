# 10 — History-sheeters (people NOT allowed on campus) — added 2026-11-30

Part of the faces module. If a person whose photo is on the list is seen on ANY camera running
`run_faces` → **thick RED CIRCLE on the face + their name** on screen, a red "ALERT" banner, and an alert is written.
The user runs the tests themselves.

## Files
| File | Job |
|---|---|
| `src/faces/history_sheeters.py` | `HistorySheeters`: sync the photos folder → vectors, `check()` a face, `alert()` |
| `src/tools/history_sheeters.py` | CLI: `sync`, `list`, `alerts [--date]` |
| `src/tools/run_faces.py` | `FaceRun(sheeters=...)` → `check_sheeters()` every frame; `_draw(..., sheeters)` red circle (`red_circle()`); startup sync in `main()` |
| `src/paths.py` | `HISTORY_SHEETERS_DIR = data/history_sheeters` (INPUT), `SHEETER_ALERTS_DIR = storage/faces/history_sheeter_alerts` (OUTPUT) |
| `tests/test_history_sheeters.py` | sync, matching, alert, one alert per visit, red circle, sample command |

## Input folder `data/history_sheeters/` (later: a UI upload saves photos here)
```
ramesh_kumar.jpg          one photo  -> name "ramesh_kumar"
suresh/front.jpg          a folder   -> name "suresh" (several photos of one person = better matching)
suresh/side.jpg
```
Today: 4 SAMPLES copied from `storage/faces/persons/` (random pick, seed 7):
`sample_1_person_0003.jpg, sample_2_person_0006.jpg, sample_3_person_0007.jpg, sample_4_person_0010.jpg`.
It is in `data/` on purpose: `storage/` is safe to delete and `--reset` deletes `storage/faces`.

## Sync (photo → vector)
- `needs_sync(folder)`: cheap, compares {photo path: file mtime} with the table (no model needed).
- `sync(folder, engine)`: new/changed photos → `engine.find(img)` → the BIGGEST face → its 512 vector → upsert.
  Unchanged photos are skipped. Deleted photos → rows removed (taken off the list). No face → skipped + warning (`report.no_face`).
- `run_faces` syncs by itself at start (only creates a face engine for it if something changed; in single-source mode that engine is reused for the run).
- One row per (photo, model): changing `--model` → photos embedded again automatically.

## Matching
- `check(embedding)` = dot product with all list vectors of the current model; best ≥ `match_at` → `SheeterHit(sheeter_id, name, similarity)`.
- `match_at` = `--sheeter-at`, default = `--found-at` of the model (antelopev2 0.50, buffalo_l 0.45).
- In `FaceRun.check_sheeters()`: a track is checked once it has `tracker.min_samples` (3) good faces, with `embedding_of(track)`
  (average of the best 5), and again every frame until it hits. Once hit, the track keeps its red circle (`sheeter_hits[track_id]`).

## Alerts — ONE per visit per camera, ONE face photo each (changed 2026-11-30)
- Visit tracked by NAME (`sheeter_seen[name]`, `sheeter_alert[name] = alert row id`), refreshed every frame while on screen.
  New alert only if never seen on this camera, or gone > `--revisit-after` (10 s). Standing 5 min = 1 alert. Back after 1 min = 2nd alert.
- `alert(hit, face_pic, box, camera, ts, face_id, quality, face_px)` saves ONLY THE FACE (`track.best_photo().pic`, crop + 40 % margin,
  enlarged to 240 px high) — NOT the whole frame — to `storage/faces/history_sheeter_alerts/<name>_<cam>_<YYYY-MM-DD_HH-MM-SS>.jpg`
  (`_2`, `_3` if the same second), a row, and a line in `alerts.jsonl`. Log: `WARNING HISTORY SHEETER ...`.
- `better_photo(alert_id, face_pic, quality)`: same visit, a face clearer by > 0.02 quality REPLACES the same file (still 1 photo per alert).
- `end_alert(alert_id, end_ts)`: when their track ends (and at the end of the run) → `end_time`, `duration_sec`.
- The red circle is drawn on screen only (`red_circle()` in `_draw`), not on the saved face photo.
- The person ALSO goes through the normal flow (stored / tracked as a normal person too) — double storing is OK (user said so).

## Tables (in `storage/faces/faces.db`)
```
history_sheeters        id, name, photo, photo_mtime, embedding (BLOB 2048 B), model, added_at   UNIQUE(photo, model)
history_sheeter_alerts  id, sheeter_id, name, camera, seen_at, end_time (UTC), duration_sec, similarity, snapshot,
                        quality, face_px, list_photo (which list photo matched), face_id (normal person id, 0 = unknown), bbox
                        (end_time, duration_sec, quality, face_px, list_photo added later: old dbs get them via NEW_COLUMNS on open)
history_sheeter_tracking  VIEW (the one to look at): name, camera, timestamp, until (LOCAL), duration_sec, similarity,
                          quality, snapshot, list_photo, face_id — in time order
```

## Commands
```
python -m src.tools.history_sheeters sync                 # after adding / removing photos
python -m src.tools.history_sheeters list
python -m src.tools.history_sheeters alerts [--date 2026-11-30]
python -m src.tools.run_faces data/faces/face.mp4 --show   # red circles on listed people
python -m src.tools.run_faces ... --sheeter-at 0.55 | --sheeters-dir <folder> | --no-sheeters
```

## Limits / next ideas (not built)
- The list is read at start: a photo added while cameras run is used after the next restart (or a periodic re-sync could be added).
- No sound / SMS / push alert yet — only screen, log, files, db.
- One clear front photo per person works; 2–3 photos (front, slight side) work better on real CCTV.
- Wrong alerts are possible (look-alikes): a guard should check the snapshot before acting.
