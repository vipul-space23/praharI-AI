# 02 — Video sources (`src/sources/video_source.py`)

One class `VideoSource(url, max_width=1280, frame_stride=1, buffered=None, pace=None,
playout_delay=6.0, youtube_max_height=720, ...)` gives frames from any input.
Used by people counting AND by faces (`run_faces.live_frames`).

Output: `Frame(image, index, timestamp)` — the image is already shrunk to `max_width`,
index = 1, 2, 3..., timestamp = unix seconds.

## 3 modes

| Input | Mode | How |
|---|---|---|
| file path (`data/demo.mp4`) | **file** | reads every frame in order, stops at the end. `frame_stride` skips frames. timestamp = `time.time()` |
| `rtsp://`, `rtmp://`, `http(s)://`, webcam `"0"` | **latest** | a reader thread keeps only the NEWEST frame (Condition + seq number). Slow detection never builds up a delay |
| YouTube or `.m3u8` (HLS) | **buffered** | frames come in bursts → keep EVERY frame in a queue (`BUFFER_FRAMES` 600, about 20 s; the oldest are dropped if full, with a warning "raise frame_stride"). `_PlaybackClock` waits `PLAYOUT_DELAY_S` 6 s, then plays at real speed (smooth, ~6 s behind live) |

- `is_live(url)`: starts with a live prefix or is a number. `is_bursty(url)`: YouTube or `.m3u8`.
- Buffered timestamps = stream time (`t_start + raw / fps`), not arrival time.
- `_PlaybackClock.wait_for(ts)`: restarts its clock if the stream time jumps by more than `RESYNC_GAP_S` (5 s) (a reconnect),
  or skips ahead if processing is behind by more than the delay.

## Reconnect

`_reader_loop`: open → read → when the stream is lost, reconnect. Waits 1 s, doubles up to 30 s.
`connected`, `reconnects`, `dropped` counters. Open/read timeouts are 10 s (`OPEN_TIMEOUT_MS`/`READ_TIMEOUT_MS`).
RTSP is forced over TCP (`OPENCV_FFMPEG_CAPTURE_OPTIONS=rtsp_transport;tcp`, if the user has not set it).

## YouTube

- `resolve_youtube(url, max_height)` uses `yt_dlp` to get the real stream URL (it expires after a few hours → resolved again on every reconnect).
  It returns `YouTubeStream(url, video_id, started_at)`; this is saved in `source.youtube`.
- Format `best[height<=720]` for counting; faces ask for 1080 (`youtube_max_height=1080`).
- "Sign in to confirm you're not a bot" → cookies: env `YTDLP_COOKIES=<file>`, or `YTDLP_COOKIES_FROM_BROWSER=firefox`,
  or `D:\project\cookies.txt` is used automatically if it exists.
- `youtube_time_url(video_id, started_at, ts)` → `https://www.youtube.com/watch?v=ID&t=123s`; returns None if the stream
  started more than 12 h ago (YouTube can't rewind that far).

## Other

- `read_one()` → one frame (used by `setup_camera`).
- `redact(url)` hides `user:pass@` in logs.
- `SourceError` = cannot open / file not found.
