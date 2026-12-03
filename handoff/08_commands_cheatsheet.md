# 08 — Commands cheat sheet

Always run from `D:\project` with the venv active (`.venv\Scripts\activate`).

## People counting
```
python -m src.tools.run_count                        # all enabled cameras, with windows (q = stop)
python -m src.tools.run_count --camera cam1          # one camera (repeat --camera for more)
python -m src.tools.run_count --headless --save      # no windows, save storage/output/<cam>_count.mp4
python -m src.tools.run_count --log-level DEBUG      # see why a track was ignored (cooldown / not moving / role)
```
Log lines: `EVENT camera=cam1 line=E1 track=7 IN`, `WARNING Z1 ...`, `SNAPSHOT ...`, `status cam1: IN=.. OUT=.. INSIDE=.. fps=..` (every 30 s).

## Drawing lines and zones
```
python -m src.tools.setup_camera --camera cam1       # L line, Z zone, BACKSPACE undo, R clear, S save, Q quit
```

## Checking a line
```
python -m src.tools.diagnose --camera cam1                      # table + storage/output/diagnose_cam1.jpg
python -m src.tools.diagnose --camera cam2 --max-frames 600     # live source needs --max-frames
```

## Counting service (Redis)
```
docker compose -f deploy/docker-compose.yml up -d
python -m src.tools.run_consumer [--name counter-2]
python -m src.tools.simulate_events [--count 100 --rate 10 --duplicates 3]
```

## Faces
```
python -m src.tools.run_faces data/faces/face.mp4 --show [--reset] [--model buffalo_l] [--start 14 --end 24]
python -m src.tools.run_faces <v1> <v2> <v3> --name cam1 --name cam2 --name cam3 --parallel --stagger 20 --show
python -m src.tools.run_faces --camera cam2 --show  |  --url <live link> --show
python -m src.tools.faces_report [--date YYYY-MM-DD] [--camera cam1] [--person 3] [--journey]
python -m src.tools.make_face_clips --url <link> [--starts 5 20 40 --length 10]
```

## Tests
```
python -m pytest -q
python -m pytest tests/test_line_counter.py -q
```

## YouTube "not a bot" error
Put `cookies.txt` in `D:\project`, or `$env:YTDLP_COOKIES_FROM_BROWSER="firefox"`.

## History-sheeters (people not allowed) — see doc 10
```
python -m src.tools.history_sheeters sync | list | alerts [--date YYYY-MM-DD]
```
Photos go in `data/history_sheeters/` (name.jpg or name/*.jpg). run_faces syncs and shows RED CIRCLES by itself. Test: `history_sheeters sample --count 4` copies 4 random captured faces to the list.
