import threading
import time

import cv2
import numpy as np
import pytest

from src.sources.video_source import SourceError, VideoSource, is_live, is_youtube, redact


def make_video(path, n=5, w=320, h=240):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    for i in range(n):
        writer.write(np.full((h, w, 3), (i * 20) % 256, dtype=np.uint8))
    writer.release()


@pytest.mark.parametrize("url,live", [
    ("rtsp://10.0.0.5/stream", True),
    ("RTSP://cam/1", True),
    ("http://cam/mjpeg", True),
    ("0", True),
    ("data/demo.mp4", False),
    (r"D:\videos\a.mp4", False),
])
def test_is_live(url, live):
    assert is_live(url) is live


def test_redact_hides_password():
    assert redact("rtsp://admin:pa55@10.0.0.5:554/s1") == "rtsp://***@10.0.0.5:554/s1"
    assert redact("data/demo.mp4") == "data/demo.mp4"


def test_file_frames_in_order_and_resized(tmp_path):
    path = tmp_path / "v.mp4"
    make_video(path, n=5, w=320, h=240)
    src = VideoSource(str(path), max_width=160)
    frames = list(src.frames(threading.Event()))
    assert [f.index for f in frames] == [1, 2, 3, 4, 5]
    assert frames[0].image.shape[:2] == (120, 160)
    assert src.connected is False  # closed after the end


def test_small_frames_not_upscaled(tmp_path):
    path = tmp_path / "v.mp4"
    make_video(path, n=1, w=320, h=240)
    assert VideoSource(str(path), max_width=1280).read_one().shape[:2] == (240, 320)


def test_stop_event_ends_file_early(tmp_path):
    path = tmp_path / "v.mp4"
    make_video(path, n=20)
    stop = threading.Event()
    got = []
    for f in VideoSource(str(path)).frames(stop):
        got.append(f)
        if len(got) == 3:
            stop.set()
    assert len(got) == 3


def test_missing_file_raises():
    with pytest.raises(SourceError):
        list(VideoSource("nope/missing.mp4").frames(threading.Event()))


class FakeCap:
    """Pretends to be a live stream that delivers `n` frames then drops."""

    def __init__(self, n):
        self.n = n

    def read(self):
        if self.n <= 0:
            return False, None
        self.n -= 1
        return True, np.zeros((480, 640, 3), np.uint8)

    def release(self):
        pass


def test_live_source_reconnects_after_drop(monkeypatch):
    src = VideoSource("rtsp://cam/stream", max_width=320, reconnect_delay=0.01)
    opens = []

    def fake_open():
        opens.append(1)
        return None if len(opens) == 2 else FakeCap(3)  # 2nd connect attempt fails

    monkeypatch.setattr(src, "_open", fake_open)
    stop = threading.Event()
    got = []
    for f in src.frames(stop):
        got.append(f)
        if len(opens) >= 3:  # dropped, failed once, connected again
            stop.set()
    assert got and got[0].image.shape[:2] == (240, 320)
    assert [f.index for f in got] == list(range(1, len(got) + 1))
    assert src.reconnects >= 1


@pytest.mark.parametrize("url,yt", [
    ("https://www.youtube.com/live/DjdUEyjx8GM", True),
    ("https://youtube.com/watch?v=abc", True),
    ("https://youtu.be/abc", True),
    ("https://m.youtube.com/watch?v=abc", True),
    ("rtsp://10.0.0.5/stream", False),
    ("https://example.com/youtube.com/x", False),
    ("data/demo.mp4", False),
])
def test_is_youtube(url, yt):
    assert is_youtube(url) is yt


def test_youtube_resolve_failure_means_retry_not_crash(monkeypatch):
    import src.sources.video_source as vs

    def offline(url, max_height=720):
        raise RuntimeError("video is offline")

    monkeypatch.setattr(vs, "resolve_youtube", offline)
    src = VideoSource("https://www.youtube.com/live/xyz")
    assert src.live
    assert src._open() is None  # reader loop will back off and try again


@pytest.mark.parametrize("url,mode", [
    ("https://www.youtube.com/live/abc", "buffered"),
    ("https://cdn.example.com/live/index.m3u8", "buffered"),
    ("rtsp://10.0.0.5/stream", "latest"),
    ("0", "latest"),
    ("data/demo.mp4", "file"),
])
def test_mode_chosen_from_url(url, mode):
    assert f"mode={mode}" in repr(VideoSource(url))


def test_file_stride_skips_frames(tmp_path):
    path = tmp_path / "v.mp4"
    make_video(path, n=10)
    frames = list(VideoSource(str(path), frame_stride=3).frames(threading.Event()))
    assert [f.index for f in frames] == [1, 2, 3, 4]  # raw frames 1, 4, 7, 10


class BurstCap(FakeCap):
    """Delivers numbered frames as fast as possible (like an HLS chunk)."""

    def __init__(self, n):
        super().__init__(n)
        self.i = 0

    def read(self):
        ok, img = super().read()
        if ok:
            self.i += 1
            img[0, 0, 0] = self.i  # remember the raw frame number in the pixel
        return ok, img


def test_buffered_keeps_every_frame_in_order(monkeypatch):
    src = VideoSource("https://cdn.example.com/live.m3u8", buffered=True, reconnect_delay=10, pace=False)
    monkeypatch.setattr(src, "_open", lambda: BurstCap(50))
    monkeypatch.setattr(src, "fps", 25.0)
    got = []
    stop = threading.Event()
    for f in src.frames(stop):
        got.append(int(f.image[0, 0, 0]))
        if len(got) == 50:
            stop.set()
    assert got == list(range(1, 51))  # nothing skipped, nothing out of order
    assert src.dropped == 0


def test_buffered_stride_and_even_timestamps(monkeypatch):
    src = VideoSource("https://cdn.example.com/live.m3u8", frame_stride=2, reconnect_delay=10, pace=False)
    monkeypatch.setattr(src, "_open", lambda: BurstCap(20))
    monkeypatch.setattr(src, "fps", 20.0)
    frames = []
    stop = threading.Event()
    for f in src.frames(stop):
        frames.append(f)
        if len(frames) == 10:
            stop.set()
    assert [int(f.image[0, 0, 0]) for f in frames] == [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]
    gaps = [b.timestamp - a.timestamp for a, b in zip(frames, frames[1:])]
    assert all(abs(g - 0.1) < 1e-6 for g in gaps)  # stream time, not burst arrival time


def test_buffered_drops_oldest_when_full(monkeypatch):
    src = VideoSource("https://cdn.example.com/live.m3u8", buffer_frames=5, reconnect_delay=10, pace=False)
    caps = iter([BurstCap(30)])  # one burst of 30 frames, then the stream is gone
    monkeypatch.setattr(src, "_open", lambda: next(caps, None))
    monkeypatch.setattr(src, "fps", 25.0)
    stop = threading.Event()
    got = []
    for f in src.frames(stop):  # nobody reads until the burst is over -> queue overflows
        if not got:
            deadline = time.time() + 5
            while src.dropped < 24 and time.time() < deadline:
                time.sleep(0.01)
        got.append(int(f.image[0, 0, 0]))
        if got[-1] == 30:
            stop.set()
    assert src.dropped in (24, 25)  # 30 frames, queue holds 5 (+1 if one was being handed out)
    assert got == sorted(got)  # still in order
    assert got[-5:] == [26, 27, 28, 29, 30]  # newest frames kept, oldest dropped


class FakeTime:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_playback_clock_buffers_then_plays_at_real_speed():
    from src.sources.video_source import _PlaybackClock

    now = FakeTime()
    clock = _PlaybackClock(delay=6.0, now=now)
    # a whole 5 s chunk arrives at once (stream times 0.0 .. 0.2 s shown here)
    assert clock.wait_for(100.0) == 6.0  # first frame: fill the buffer
    now.t += 6.0
    assert clock.wait_for(100.0 + 1 / 30) == pytest.approx(1 / 30)  # then one frame per 1/30 s
    now.t += 1 / 30
    assert clock.wait_for(100.0 + 2 / 30) == pytest.approx(1 / 30)


def test_playback_clock_never_waits_when_behind_a_little():
    from src.sources.video_source import _PlaybackClock

    now = FakeTime()
    clock = _PlaybackClock(delay=6.0, now=now)
    clock.wait_for(0.0)
    now.t += 6.0 + 2.0  # processing was 2 s slow
    assert clock.wait_for(1.0) == 0.0  # late frame: show it now, no waiting
    assert clock.resyncs == 0  # still within the buffer, keep the clock


def test_playback_clock_restarts_after_stream_jump():
    from src.sources.video_source import _PlaybackClock

    now = FakeTime()
    clock = _PlaybackClock(delay=6.0, now=now)
    clock.wait_for(50.0)
    now.t += 6.0
    assert clock.wait_for(10.0) == 6.0  # stream time went backwards (reconnect): buffer again
    assert clock.wait_for(500.0) == 6.0  # big jump forward: buffer again
    assert clock.resyncs == 2


def test_playback_clock_skips_ahead_when_far_behind():
    from src.sources.video_source import _PlaybackClock

    now = FakeTime()
    clock = _PlaybackClock(delay=6.0, now=now)
    clock.wait_for(0.0)
    now.t += 6.0 + 10.0  # stalled 10 s, more than the 6 s buffer
    assert clock.wait_for(1.0) == 0.0
    assert clock.resyncs == 1
    assert clock.wait_for(1.0 + 1 / 30) == pytest.approx(1 / 30)  # smooth again from here


def test_pacing_only_for_buffered_streams():
    assert VideoSource("https://www.youtube.com/live/abc").pace is True
    assert VideoSource("rtsp://10.0.0.5/stream").pace is False
    assert VideoSource("data/demo.mp4").pace is False
    assert VideoSource("https://www.youtube.com/live/abc", pace=False).pace is False
