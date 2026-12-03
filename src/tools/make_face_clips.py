"""Get a test video for faces and cut it into short clips.

    python -m src.tools.make_face_clips --url https://youtu.be/Szt_kHWKwNo
    python -m src.tools.make_face_clips --url <link> --starts 5 20 40 --length 10

Result:
    data/faces/face.mp4                       the full video
    data/faces/clip1.mp4, clip2.mp4, ...      --length seconds, starting at each --starts second

Downloads video only (no sound: not needed for faces), at most 1080p, as one mp4 file,
so no ffmpeg is needed. Clips are cut with OpenCV.
"""

import argparse
import sys
from pathlib import Path

import cv2

from src.paths import COOKIES_FILE, ROOT

FACES_DIR = ROOT / "data" / "faces"


def download(url: str, out: Path) -> None:
    import yt_dlp

    opts = {
        # mp4 video only, <= 1080p (faces need detail); fall back to any mp4, then anything
        "format": "bestvideo[height<=1080][ext=mp4]/best[height<=1080][ext=mp4]/best",
        "outtmpl": str(out),
        "overwrites": True,
        "quiet": False,
    }
    if COOKIES_FILE.exists():  # same cookies.txt as the YouTube cameras
        opts["cookiefile"] = str(COOKIES_FILE)
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])


def cut(src: Path, out: Path, start_s: float, length_s: float) -> int:
    """Copy frames from start_s to start_s + length_s into a new mp4. Returns frames written."""
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    written = 0
    for _ in range(int(length_s * fps)):
        ok, frame = cap.read()
        if not ok:  # video ended early
            break
        writer.write(frame)
        written += 1
    writer.release()
    cap.release()
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--url", help="YouTube link. Leave out to only cut an existing face.mp4")
    ap.add_argument("--starts", type=float, nargs="+", default=[5, 20, 40],
                    help="start second of each clip (default: 5 20 40)")
    ap.add_argument("--length", type=float, default=10, help="clip length in seconds (default 10)")
    args = ap.parse_args(argv)

    FACES_DIR.mkdir(parents=True, exist_ok=True)
    full = FACES_DIR / "face.mp4"

    if args.url:
        print(f"downloading {args.url} -> {full}")
        download(args.url, full)
    if not full.exists():
        print(f"{full} not found. Pass --url, or put the video there yourself.")
        return 1

    cap = cv2.VideoCapture(str(full))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    print(f"face.mp4: {duration:.0f} s, {fps:.0f} fps, {size[0]}x{size[1]}")

    for i, start in enumerate(args.starts, 1):
        if start >= duration:
            print(f"clip{i}: start {start:g}s is after the end ({duration:.0f}s), skipped")
            continue
        out = FACES_DIR / f"clip{i}.mp4"
        n = cut(full, out, start, args.length)
        print(f"clip{i}.mp4: {start:g}s -> {start + n / fps:.0f}s ({n} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
