"""
Frames from a video file or a live camera, behind one interface.

File     : read every frame in order, stop at the end.
Live     : rtsp://, rtmp://, http(s)://, YouTube links, or a webcam index like "0".
           Reconnects by itself with backoff. Two ways of handing frames on:

  latest   (CCTV / RTSP, webcams) frames arrive steadily; keep only the NEWEST,
           so slow detection never builds up a delay.
  buffered (YouTube / HLS .m3u8) frames arrive in bursts of a few seconds;
           keep EVERY frame in order in a queue, so time between frames stays
           even and the tracker does not see people jump. A playback clock
           waits ``playout_delay`` seconds to fill up, then hands frames out at
           real speed, so the picture is smooth (like the YouTube player,
           a few seconds behind live).

``frame_stride`` = process every Nth frame (files and buffered streams).
"""

import logging
import os
import queue
import re
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from src.paths import COOKIES_FILE

log = logging.getLogger(__name__)

LIVE_PREFIXES = ("rtsp://", "rtsps://", "rtmp://", "http://", "https://")
OPEN_TIMEOUT_MS = 10_000
READ_TIMEOUT_MS = 10_000
BUFFER_FRAMES = 600  # buffered mode: about 20 s at 30 fps before the oldest are dropped
PLAYOUT_DELAY_S = 6.0  # buffered mode: fill this much first, then play at real speed
RESYNC_GAP_S = 5.0  # a jump in stream time bigger than this restarts the playback clock

# RTSP over TCP: no smeared frames from lost UDP packets. Users can still override it.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")


class SourceError(RuntimeError):
    pass


@dataclass(frozen=True)
class Frame:
    image: np.ndarray  # already resized to the working size
    index: int  # 1, 2, 3 ... frames delivered by this source
    timestamp: float  # unix seconds when the frame was captured


YOUTUBE_RE = re.compile(r"^https?://(www\.|m\.)?(youtube\.com|youtu\.be)/", re.IGNORECASE)
YOUTUBE_MAX_HEIGHT = 720
YOUTUBE_REWIND_S = 12 * 3600  # YouTube keeps at most the last 12 h of a live stream
DEFAULT_COOKIES = str(COOKIES_FILE)  # D:\project\cookies.txt, used if it exists


def is_live(url: str) -> bool:
    return url.lower().startswith(LIVE_PREFIXES) or url.isdigit()


def is_youtube(url: str) -> bool:
    return bool(YOUTUBE_RE.match(url))


def is_bursty(url: str) -> bool:
    """Streams delivered in chunks (YouTube, HLS) rather than frame by frame."""
    return is_youtube(url) or ".m3u8" in url.lower()


@dataclass(frozen=True)
class YouTubeStream:
    url: str  # the real stream URL OpenCV reads
    video_id: str  # e.g. "Q71sLS8h9a4"
    started_at: float | None  # unix seconds the live stream began (None = unknown)


def youtube_time_url(video_id: str, started_at: float | None, ts: float) -> str | None:
    """Link that opens the video at the moment ``ts`` (unix seconds). None if unknown."""
    if not video_id or started_at is None or ts < started_at:
        return None
    if ts - started_at > YOUTUBE_REWIND_S:  # YouTube cannot rewind that far: link would not work
        return None
    return f"https://www.youtube.com/watch?v={video_id}&t={int(ts - started_at)}s"


def resolve_youtube(url: str, max_height: int = YOUTUBE_MAX_HEIGHT) -> YouTubeStream:
    """Turn a YouTube page/live link into the real stream URL OpenCV can read.

    The returned URL expires after a few hours, so call this on every (re)connect.
    """
    import yt_dlp  # only needed for YouTube sources

    opts = {
        "quiet": True,
        "no_warnings": True,
        "format": f"best[height<={max_height}][vcodec!=none]/bestvideo[height<={max_height}]",
    }
    # YouTube sometimes says "Sign in to confirm you're not a bot".
    # Fix: give yt-dlp your YouTube login cookies, one of these two ways:
    #   YTDLP_COOKIES=D:\project\cookies.txt      (cookies file exported from browser)
    #   YTDLP_COOKIES_FROM_BROWSER=firefox         (read cookies straight from a browser)
    # If neither is set, a cookies.txt in the project folder is used automatically.
    cookie_file = os.environ.get("YTDLP_COOKIES")
    if not cookie_file and os.path.exists(DEFAULT_COOKIES):
        cookie_file = DEFAULT_COOKIES
    browser = os.environ.get("YTDLP_COOKIES_FROM_BROWSER")
    if cookie_file:
        opts["cookiefile"] = cookie_file
    elif browser:
        opts["cookiesfrombrowser"] = (browser,)
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    stream_url = info.get("url") if info else None
    if not stream_url:
        raise SourceError(f"no playable video stream found for {url}")
    started = info.get("release_timestamp") or info.get("timestamp")
    return YouTubeStream(stream_url, info.get("id") or "", float(started) if started else None)


def redact(url: str) -> str:
    """Hide user:password in URLs before logging them."""
    return re.sub(r"(://)[^/@]+@", r"\1***@", url)


class VideoSource:
    def __init__(
        self,
        url: str,
        max_width: int = 1280,
        reconnect_delay: float = 1.0,
        max_reconnect_delay: float = 30.0,
        frame_stride: int = 1,
        buffered: bool | None = None,  # None = decide from the URL
        buffer_frames: int = BUFFER_FRAMES,
        pace: bool | None = None,  # buffered mode: play at real speed. None = yes
        playout_delay: float = PLAYOUT_DELAY_S,
        youtube_max_height: int = YOUTUBE_MAX_HEIGHT,  # faces want 1080, counting is fine at 720
    ):
        if frame_stride < 1:
            raise ValueError("frame_stride must be >= 1")
        self.url = url
        self.live = is_live(url)
        self.buffered = self.live and (is_bursty(url) if buffered is None else buffered)
        self.max_width = max_width
        self.reconnect_delay = reconnect_delay
        self.max_reconnect_delay = max_reconnect_delay
        self.frame_stride = frame_stride
        self.buffer_frames = buffer_frames
        self.pace = self.buffered if pace is None else (pace and self.buffered)
        self.playout_delay = playout_delay
        self.fps = 0.0
        self.connected = False
        self.reconnects = 0
        self.dropped = 0  # buffered mode: frames dropped because processing fell behind
        self.youtube: YouTubeStream | None = None  # set after a YouTube link is resolved
        self.youtube_max_height = youtube_max_height

    def __repr__(self) -> str:
        mode = "buffered" if self.buffered else "latest" if self.live else "file"
        return f"VideoSource({redact(self.url)!r}, mode={mode}, stride={self.frame_stride})"

    # ---------- public ----------

    def frames(self, stop: threading.Event) -> Iterator[Frame]:
        """Yield frames until the file ends, or until ``stop`` is set (live)."""
        if self.buffered:
            yield from self._buffered_frames(stop)
        elif self.live:
            yield from self._latest_frames(stop)
        else:
            yield from self._file_frames(stop)

    def read_one(self) -> np.ndarray:
        """Grab a single resized frame (used by setup tools)."""
        cap = self._open()
        if cap is None:
            raise SourceError(f"cannot open {redact(self.url)}")
        try:
            ok, img = cap.read()
        finally:
            cap.release()
        if not ok:
            raise SourceError(f"cannot read a frame from {redact(self.url)}")
        return self._resize(img)

    # ---------- opening ----------

    def _open(self) -> cv2.VideoCapture | None:
        if self.url.isdigit():
            cap = cv2.VideoCapture(int(self.url))
        elif self.live:
            target = self.url
            if is_youtube(self.url):
                try:
                    self.youtube = resolve_youtube(self.url, self.youtube_max_height)
                    target = self.youtube.url
                except Exception as exc:  # network down, video offline, yt-dlp outdated
                    log.warning("%s: cannot resolve YouTube stream: %s", self.url, exc)
                    return None
            cap = cv2.VideoCapture(
                target,
                cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
                 cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS],
            )
        else:
            if not os.path.exists(self.url):
                raise SourceError(f"video file not found: {self.url}")
            cap = cv2.VideoCapture(self.url)

        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        return cap

    def _resize(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        if w <= self.max_width:
            return img
        scale = self.max_width / w
        return cv2.resize(img, (self.max_width, int(h * scale)), interpolation=cv2.INTER_AREA)

    # ---------- file ----------

    def _file_frames(self, stop: threading.Event) -> Iterator[Frame]:
        cap = self._open()
        if cap is None:
            raise SourceError(f"cannot open {self.url}")
        self.connected = True
        try:
            raw = 0
            index = 0
            while not stop.is_set():
                ok, img = cap.read()
                if not ok:
                    log.info("%s: end of file after %d frames", self.url, raw)
                    return
                raw += 1
                if (raw - 1) % self.frame_stride:
                    continue
                index += 1
                yield Frame(self._resize(img), index, time.time())
        finally:
            self.connected = False
            cap.release()

    # ---------- live: latest frame only ----------

    def _latest_frames(self, stop: threading.Event) -> Iterator[Frame]:
        closed = threading.Event()  # set when the consumer stops iterating

        def halted() -> bool:
            return stop.is_set() or closed.is_set()

        cond = threading.Condition()
        latest: dict = {"img": None, "ts": 0.0, "seq": 0}

        def on_frame(img: np.ndarray, ts: float) -> None:
            with cond:
                latest["img"], latest["ts"] = img, ts
                latest["seq"] += 1
                cond.notify_all()

        reader = self._start_reader(halted, on_frame, stride=1)
        seen = 0
        index = 0
        try:
            while not halted():
                with cond:
                    cond.wait_for(lambda: latest["seq"] != seen or halted(), timeout=1.0)
                    if latest["seq"] == seen:
                        continue
                    img, ts, seen = latest["img"], latest["ts"], latest["seq"]
                index += 1
                yield Frame(self._resize(img), index, ts)
        finally:
            closed.set()
            with cond:
                cond.notify_all()
            reader.join(timeout=READ_TIMEOUT_MS / 1000 + 1)

    # ---------- live: every frame, in order ----------

    def _buffered_frames(self, stop: threading.Event) -> Iterator[Frame]:
        closed = threading.Event()

        def halted() -> bool:
            return stop.is_set() or closed.is_set()

        buf: queue.Queue[tuple[np.ndarray, float]] = queue.Queue(maxsize=self.buffer_frames)

        def on_frame(img: np.ndarray, ts: float) -> None:
            while True:
                try:
                    buf.put_nowait((img, ts))
                    return
                except queue.Full:  # processing is too slow: drop the oldest frame
                    try:
                        buf.get_nowait()
                    except queue.Empty:
                        pass
                    self.dropped += 1
                    if self.dropped % 100 == 1:
                        log.warning("%s: processing behind the stream, dropped %d frames "
                                    "(raise frame_stride)", redact(self.url), self.dropped)

        reader = self._start_reader(halted, on_frame, stride=self.frame_stride)
        clock = _PlaybackClock(self.playout_delay)
        index = 0
        try:
            while not halted():
                try:
                    img, ts = buf.get(timeout=1.0)
                except queue.Empty:
                    continue
                if self.pace:
                    _sleep(clock.wait_for(ts), halted)
                    if halted():
                        break
                index += 1
                yield Frame(self._resize(img), index, ts)
        finally:
            closed.set()
            reader.join(timeout=READ_TIMEOUT_MS / 1000 + 1)

    # ---------- shared reader thread ----------

    def _start_reader(self, halted: Callable[[], bool],
                      on_frame: Callable[[np.ndarray, float], None],
                      stride: int) -> threading.Thread:
        reader = threading.Thread(
            target=self._reader_loop, args=(halted, on_frame, stride),
            name=f"reader-{threading.current_thread().name}", daemon=True,
        )
        reader.start()
        return reader

    def _reader_loop(self, halted: Callable[[], bool],
                     on_frame: Callable[[np.ndarray, float], None], stride: int) -> None:
        delay = self.reconnect_delay
        name = redact(self.url)
        while not halted():
            cap = self._open()
            if cap is None:
                log.warning("%s: cannot connect, retry in %.0fs", name, delay)
                _sleep(delay, halted)
                delay = min(delay * 2, self.max_reconnect_delay)
                continue

            log.info("%s: connected (%.1f fps)", name, self.fps)
            self.connected = True
            delay = self.reconnect_delay
            # Bursty streams: frames arrive in chunks, so stamp them by stream time
            # (start + n / fps) instead of arrival time.
            t_start = time.time()
            raw = 0
            try:
                while not halted():
                    ok, img = cap.read()
                    if not ok:
                        log.warning("%s: stream lost, reconnecting", name)
                        self.reconnects += 1
                        break
                    raw += 1
                    if (raw - 1) % stride:
                        continue
                    ts = t_start + raw / self.fps if self.buffered else time.time()
                    on_frame(img, ts)
            finally:
                self.connected = False
                cap.release()
            _sleep(delay, halted)


class _PlaybackClock:
    """Maps stream time to wall time: frame at stream time ts is due at
    start + delay + (ts - first_ts). Restarts after a reconnect (time jump) or
    when processing has fallen further behind than the buffer."""

    def __init__(self, delay: float, now: Callable[[], float] = time.monotonic):
        self.delay = delay
        self.now = now
        self.anchor_wall: float | None = None
        self.anchor_ts = 0.0
        self.last_ts: float | None = None
        self.resyncs = 0

    def wait_for(self, ts: float) -> float:
        """Seconds to wait before showing the frame stamped ``ts`` (0 = now)."""
        jumped = self.last_ts is not None and not (0 <= ts - self.last_ts <= RESYNC_GAP_S)
        if self.anchor_wall is None or jumped:
            if self.anchor_wall is None:
                log.info("buffering %.0f s for smooth playback", self.delay)
            else:
                self.resyncs += 1
            self.anchor_wall, self.anchor_ts = self.now() + self.delay, ts
        self.last_ts = ts
        wait = self.anchor_wall + (ts - self.anchor_ts) - self.now()
        if wait < -self.delay:  # far behind: skip ahead instead of racing to catch up
            self.resyncs += 1
            self.anchor_wall, self.anchor_ts = self.now(), ts
            return 0.0
        return max(0.0, wait)


def _sleep(seconds: float, halted: Callable[[], bool]) -> None:
    end = time.monotonic() + seconds
    while not halted() and time.monotonic() < end:
        time.sleep(min(0.1, max(0.0, end - time.monotonic())))  # exact, but still stoppable
