"""Run: python -m ar_wordsearch --source 0 --words words.txt

Command line and the live loop that connects all the stages.
"""
import argparse
import time
from pathlib import Path

import cv2

from . import video
from .video import Timer, VideoSource

WINDOW = "AR Word Search"
VIEWS = ("color", "gray", "otsu", "adaptive")


def load_words(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip().upper() for line in lines if line.strip()]


def render(frame, view, method, timer):
    with timer.stage("preprocess"):
        if view == "color":
            return frame.copy()
        gray = video.denoise(video.to_gray(frame), method)
        if view == "otsu":
            gray = video.binarize_otsu(gray)
        elif view == "adaptive":
            gray = video.binarize_adaptive(gray)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def draw_status(image, lines):
    for i, text in enumerate(lines):
        origin = (10, 30 + 28 * i)
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)


def fit(image, max_width=1280, max_height=720):
    """Shrink for display only; processing always uses the original frame."""
    scale = min(1.0, max_width / image.shape[1], max_height / image.shape[0])
    if scale == 1.0:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def save_snapshot(frame, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"snapshot_{int(time.time() * 1000)}.png"
    cv2.imwrite(str(path), frame)
    print(f"saved {path}")


def run(source, words_path, snapshot_dir, display=True, max_frames=None):
    words = load_words(words_path)
    source_video = VideoSource(source)
    timer = Timer()
    view, filter_index = 0, 1
    frame, paused, count = None, False, 0
    print(f"words: {', '.join(words)}")
    print("keys: q quit | space pause | s snapshot | v view | f filter")

    try:
        while max_frames is None or count < max_frames:
            if not paused:
                with timer.stage("capture"):
                    frame = source_video.read()
                if frame is None:
                    break
                count += 1
                timer.tick()

            method = video.FILTERS[filter_index]
            output = render(frame, VIEWS[view], method, timer)
            if not display:
                continue

            shown = fit(output)
            draw_status(shown, [
                f"FPS {timer.fps():.1f}{'  PAUSED' if paused else ''}",
                f"view: {VIEWS[view]}  filter: {method}",
                "  ".join(f"{n} {ms:.1f}ms" for n, ms in timer.stage_ms().items()),
            ])
            cv2.imshow(WINDOW, shown)

            key = cv2.waitKey(30 if paused else 1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
                timer.pause()
            elif key == ord("s"):
                save_snapshot(frame, snapshot_dir)
            elif key == ord("v"):
                view = (view + 1) % len(VIEWS)
            elif key == ord("f"):
                filter_index = (filter_index + 1) % len(video.FILTERS)
    finally:
        source_video.release()
        cv2.destroyAllWindows()

    stages = ", ".join(f"{n} {ms:.1f}ms" for n, ms in timer.stage_ms().items())
    print(f"frames: {count} | median FPS: {timer.fps():.1f} | {stages}")


def main():
    parser = argparse.ArgumentParser(prog="ar_wordsearch")
    parser.add_argument("--source", default="0",
                        help="camera index, video file, image file or image folder")
    parser.add_argument("--words", default="words.txt", help="one word per line")
    parser.add_argument("--snapshots", default="snapshots", help="folder for saved frames")
    parser.add_argument("--no-display", action="store_true", help="run without a window")
    parser.add_argument("--max-frames", type=int, default=None, help="stop after N frames")
    args = parser.parse_args()
    run(args.source, args.words, args.snapshots,
        display=not args.no_display, max_frames=args.max_frames)


if __name__ == "__main__":
    main()
