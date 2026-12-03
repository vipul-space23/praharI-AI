# 07 — Face recognition (`src/faces/` + `src/tools/run_faces.py`)

Separate from people counting. Finds faces, turns each into 512 numbers (ArcFace), compares with
a SQLite database, and logs each visit as **NOT_FOUND (new person stored)**, **DETECTED (known)** or **UNSURE**.

⚠️ Working rule: the user runs the face tests and face runs themselves. Claude does not run them unless asked.
⚠️ insightface models are licensed for NON-COMMERCIAL research only.

## Files
| File | Job |
|---|---|
| `engine.py` | the only file that imports insightface. SCRFD finds faces, ArcFace makes the 512 numbers |
| `quality.py` | photo score 0..1 |
| `tracker.py` | follows a face across frames → one visit = one decision |
| `matcher.py` | compares with the db, using 2 thresholds |
| `db.py` | SQLite storage (no AI) |
| `logger.py` | photos + sighting row + JSON line |
| `tools/run_faces.py` | the program: `FaceRun` (one source), `run_parallel` (many), CLI |
| `tools/faces_report.py` | who came on a day / journeys |
| `tools/make_face_clips.py` | downloads a test video (yt-dlp, ≤1080p, video only) + cuts clips with OpenCV |

## engine.py — `FaceEngine(min_score=0.6, det_size=(640,640), min_face_px=20, model="antelopev2")`
- Models: `antelopev2` (ArcFace R100, default, more accurate) / `buffalo_l` (R50, faster). Saved in `models/insightface/`.
  **Vectors from the 2 models can't be compared** (the db stores the model on every vector).
- `fix_nested_model_folder`: antelopev2's zip unpacks one folder too deep → files are moved up (and it retries once).
- `pick_device()`: imports torch first (loads the CUDA DLLs on Windows), `ort.preload_dlls()`, CUDA if available, else CPU.
- `FaceAnalysis(allowed_modules=["detection","recognition"])` (no age/gender).
- `detect(image)` = cheap, boxes + 5 keypoints only, drops score < 0.6 and faces < 20 px. `embedding=None`.
- `embed(image, face)` = the slow ArcFace step; `emb_norm` = raw length (how sure ArcFace is), embedding normalised to length 1.
- `Face(box, score, embedding, kps, emb_norm)`, `.size` = the smaller side.

## quality.py
`quality = size × sharp × frontal × det_score × brightness × arcface_norm` (each 0..1; one bad part pulls the whole score down).
- size: `min(size/80, 1)`; sharp: Laplacian variance `s/(s+100)`; frontal: nose x vs the middle of the eyes (`1 - 2*off`);
  brightness: grey mean 60..200 = 1; norm: `emb_norm/25`.
- `pre_quality` = everything except the ArcFace part (known BEFORE running ArcFace).

## tracker.py — `FaceTracker(min_samples=3, min_face_px=20, max_missing=5, max_samples=60, enough=5)`
- Greedy matching: IoU > 0.1, else centre gap < 1.5 face widths (score 0.05). Faces nobody claims = new tracks.
- Each track collects `Sample(face, pic (crop + 40% margin), video_time, sharp, quality)`.
- READY (returned by `update`) = not decided + ≥ 3 faces ≥ min_face_px → early guess.
- FINISHED = missing > 5 processed frames → `pop_finished()`; `close_all()` at the end.
- Saving ArcFace work: once decided with ≥ 5 samples, ArcFace runs only if `pre_quality` > the worst of the best 5 (`arcface_skipped` counter).
- Memory: more than 60 samples → keep the best 30 by quality.
- `top(n)`, `best_photo()`, `photos(n, min_gap_s)`. Known weakness: greedy centre-gap matching can swap two people (a ByteTrack-style fix was not done).

## matcher.py — 2 thresholds
| best similarity | status | db |
|---|---|---|
| ≥ found_at | DETECTED | update the person |
| new_below … found_at | UNSURE | nothing stored (photo → crops/unsure/) |
| < new_below or db empty | NOT_FOUND | new person stored (if allowed) |

`LINES = {"buffalo_l": (0.45, 0.30), "antelopev2": (0.50, 0.40)}` (`lines_for(model)`); `--found-at` / `--new-below` override them.
- `best_match` = `matrix @ embedding` (dot product = cosine), the best vector over ALL templates of all people. Plain numpy (FAISS was skipped on purpose).
- `peek()` = guess only, no change. `match()` = final + db update (inside `db.lock`). `store_if_new()` = early store while on screen. `confirm_new()` = a person stored early leaves → add the visit's best vector, times_seen unchanged.
- `Match(status, face_id, similarity, template)`; template text like "added 3/5", "replaced 5/5", "kept 5/5".

## db.py — `FaceDB(path, model)` (thread-safe: `RLock` on every method; WAL mode; timeout 10 s)
Tables:
- `cameras(id, source, source_type, added_at)`
- `faces(id, embedding [first vector, kept for old dbs], first_seen, last_seen, times_seen, first_video, image [the one person photo, persons/person_000N_...jpg], image_quality, last_camera, label)`
- `templates(id, face_id, embedding BLOB 2048 bytes, quality, image, added_at, model)` — **up to 5 per person per model, never averaged**
- `sightings(id, face_id, status not_found/detected/unsure, similarity, video, video_time, image, seen_at, camera, start_time, end_time, duration_sec, frames_seen, best_quality, bbox)`
- VIEW `tracking` (changed again 2026-11-30): ONE ROW PER APPEARANCE → `person_id, camera, timestamp (local), snapshot`. Seen on cam1, cam2, cam3 = 3 rows. Sorted by TIME (order people appeared), not grouped by person. snapshot = faces.image = that person's one photo (same on all their rows; "" until the first visit ends). UNSURE left out. Tests: `test_tracking_view_one_row_per_appearance`, `test_tracking_snapshot_is_that_persons_one_photo`.
- VIEW `persons` (added 2026-11-30): one row per person → `person_id, times_seen` (sightings without UNSURE), `status` (`not_found` if seen once, `found` if seen again — only these 2 values), `vector` (BEST template BLOB by quality, falls back to faces.embedding; read with `np.frombuffer(v, np.float32)`), `snapshot` (= faces.image, the person photo path relative to D:\project).
- Both are VIEWS in `VIEWS = {"tracking": ..., "persons": ...}`; they are (re)made automatically when the db is opened if their SQL changed. Test: `test_tracking_view_cameras_and_timestamps`, `test_persons_view_count_status_vector_snapshot`.
- Times are UTC text; shown in local time when printed.
- `update_face`: always last_seen / last_camera / times_seen (+0 if `count_visit=False`). Vector: < 5 → ADDED; 5 and quality > worst + 0.05 (`REPLACE_MARGIN`) → REPLACED; else KEPT. `add_vector=False` → KEPT (unclear faces never become part of a person).
- `all_embeddings()` is cached; it re-reads when `PRAGMA data_version` changes (another terminal wrote to the db).
- On open, old dbs are upgraded: new columns, 'new'/'known' → 'not_found'/'detected', old single vectors copied into templates.
- Others: `add_face, add_camera, add_sighting, set_image, profile_quality, people_without_vectors, template_count, sightings_between`.

## logger.py — `FaceLogger(out_dir, db)`
Changed 2026-11-30 (user request): **ONE photo per person, saved ONCE** — the first time they are seen
(the best face of that first visit, enlarged to 240 px high). Never replaced, no photo per visit.
```
storage/faces/faces.db
storage/faces/faces.jsonl
storage/faces/persons/person_0001_cam1_2026-11-28_10-15-32.jpg          person id + camera + local time first seen
storage/faces/crops/unsure/maybe_0003_sim0.38_<time>_<cam>_t9_q0.22.jpg  UNSURE, not a person photo (to check by eye)
```
- `update_profile(face_id, best, video, start_ts)` saves only if `db.image_of(face_id)` is empty (inside `db.lock`).
- `faces.image`, `sightings.image` and JSON `image`/`profile` all point to that one photo (UNSURE: the unsure photo, profile "").
- `new_profile` = True only on the visit that saved the photo. Old dbs keep their old `crops/face_000N/profile.jpg` path.
JSON line fields: time, status, face_id, similarity, camera, start_time, end_time, duration_sec, bbox, video, seen_from, seen_to,
video_time, image, profile, new_profile, quality, face_px, det_score, samples, early_guess, changed, templates.

## run_faces.py — `FaceRun.run(frames, name, ...)`
Per frame: `engine.detect` → `tracker.update(..., embed=engine.embed)` → READY tracks get **A = early guess** (`peek`, label only) →
`check_open_tracks()` → finished tracks get **B = final decision** `finish()`.
- Query vector of a visit = **average of its best 5 faces** (`embedding_of`; only the stored templates are never averaged).
- **Early store** (default): a clear person on screen with nobody like them in the db is stored NOW (`store_if_new`) → other cameras can find them at once (label "id N NEW"). `--store-at-leave` = old way.
- `is_junk`: best quality < 0.05 (`MIN_STORE_QUALITY`), or < 2 samples (`MIN_STORE_FRAMES`), or best face < 40 px (`MIN_NEW_FACE_PX`) → never stored as NEW (it can still be DETECTED / UNSURE).
- **VISITS (24/7 fix, 2026-11-30):** `visits: {face_id: Visit(status, last_seen, logged)}` per camera run, in VIDEO seconds
  (live = real seconds). One visit = from appearing until gone longer than `--revisit-after` (default `REVISIT_AFTER_S` = 10 s).
  - gone ≤ 10 s (tracker lost them, turned away) = SAME visit → no new row, never DETECTED while they have not really left.
  - gone > 10 s, then back = NEW visit → new row in sightings / tracking (DETECTED), times_seen +1. (Before the fix: one row per run forever.)
  - `new_here(fid, t)` = this camera stored them NEW on the current visit → a split piece stays NEW (`confirm_new`).
  - `keep_visits_alive()` every frame: a known person still on screen (stored_id or DETECTED early guess) refreshes `last_seen` (20 min standing = 1 visit).
  - `forget_old_visits()` every 500 frames drops old visits (memory flat 24/7). `unsure_seen`: each "maybe X" once per visit.
  - `counted = people on a current visit` → times_seen goes up once per visit.
  - `FaceTrack.seen_from / seen_to` = video time of the first / last frame the face was found (samples can skip frames).
  - Tests: `test_back_after_long_gap_is_a_new_row_detected`, `test_gone_only_a_moment_is_the_same_visit`, `test_revisit_after_setting`.
- Window colours: green DETECTED, yellow UNSURE, orange NEW / NOT FOUND, grey still checking.
- Files: `--fps 5` (stride = fps / 5), `--start`, `--end`. Live: `VideoSource` latest mode, width up to 1920, YouTube 1080p; fps for saving = 2.
- `run_parallel`: one thread + its OWN FaceEngine per source, one shared db + matcher; windows on the main thread; `--stagger N` starts source i after i×N s.
- At the end it prints a summary per source (NOT FOUND / DETECTED / UNSURE / ignored / early guess changed, how much ArcFace was saved).

The user's test goal: the same video as cam1/cam2/cam3 with `--stagger 20` → cam1 stores the people (NEW), cam2 + cam3 must show only DETECTED.
The original user db backup is in `storage/faces_backup`.

## Commands
```
python -m src.tools.run_faces data/faces/face.mp4 --reset --show
python -m src.tools.run_faces data/faces/face.mp4 --model buffalo_l
python -m src.tools.run_faces data/faces/face.mp4 data/faces/face.mp4 data/faces/face.mp4 --name cam1 --name cam2 --name cam3 --parallel --stagger 20 --end 30 --show
python -m src.tools.run_faces --camera cam2 --show            # from cameras.yaml
python -m src.tools.run_faces --url https://www.youtube.com/live/<id> --show   # name = yt_<id>
python -m src.tools.faces_report --date 2026-11-28 [--camera cam1] | --person 3 | --journey
python -m src.tools.make_face_clips --url <link> --starts 5 20 40 --length 10
```
Other flags: `--det-size 640` (960/1280 for small faces), `--min-face 20`, `--min-quality`, `--min-frames`, `--min-new-px 40` (clear CCTV: 60), `--save`, `--reset` (deletes storage/faces).
Changing the model → use `--reset` (people stored with another model can't be recognised; a warning is printed).
