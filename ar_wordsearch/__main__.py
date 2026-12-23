"""The live loop that connects all the stages.

Run: python -m ar_wordsearch --source 0 --words words.txt
"""
import argparse
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from . import grid, video

WINDOW = "AR Word Search"
VIEWS = ("color", "otsu", "adaptive")
SNAPSHOTS = Path("snapshots")


def load_words(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    words = []
    for line in lines:
        word = line.strip().upper()
        if word != "":  # skip empty lines
            words.append(word)
    return words


def apply_view(frame, view):
    if view == "color":
        return frame
    gray = video.denoise(video.to_gray(frame))
    if view == "otsu":
        binary = video.binarize_otsu(gray)
    else:
        binary = video.binarize_adaptive(gray)
    return cv.cvtColor(binary, cv.COLOR_GRAY2BGR)


def draw_grid(image, found):
    """Outline of the grid and the center of every cell."""
    cv.polylines(image, [found.corners.astype(np.int32)], True, (0, 0, 255), 2)
    for row in range(found.rows):
        for col in range(found.cols):
            x, y = found.cell_center(row, col)
            cv.circle(image, (int(x), int(y)), 3, (0, 180, 0), -1)


def show(image, text):
    # shrunk for display only; processing uses the full frame
    scale = min(1, 1280 / image.shape[1], 720 / image.shape[0])
    image = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    cv.putText(image, text, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv.putText(image, text, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
    cv.imshow(WINDOW, image)


def save_snapshot(frame):
    SNAPSHOTS.mkdir(exist_ok=True)
    path = SNAPSHOTS / f"snapshot_{int(time.time() * 1000)}.png"
    cv.imwrite(str(path), frame)
    print(f"saved {path}")


def main():
    parser = argparse.ArgumentParser(prog="ar_wordsearch")
    parser.add_argument("--source", default="0",
                        help="camera index, video file, image or image folder")
    parser.add_argument("--words", default="words.txt", help="one word per line")
    args = parser.parse_args()

    print("words:", ", ".join(load_words(args.words)))
    print("keys: q/Esc quit | space pause | s snapshot | v view | g flat grid")
    source = video.VideoSource(args.source)
    timer = video.Timer()
    view = 0
    show_flat = False

    while True:
        start = time.perf_counter()
        frame = source.read()
        if frame is None:
            break
        timer.add("capture", start)

        process_start = time.perf_counter()
        output = apply_view(frame, VIEWS[view]).copy()  # never draw on the frame
        timer.add("process", process_start)

        grid_start = time.perf_counter()
        found = grid.detect_grid(frame)
        timer.add("grid", grid_start)

        status = "no grid"
        if found is not None:
            draw_grid(output, found)
            status = f"grid {found.rows}x{found.cols}"
            if show_flat:
                cv.imshow("Flat grid", found.warped)

        show(output, f"FPS {timer.fps():.1f}  view: {VIEWS[view]}  {status}")
        key = cv.waitKey(1) & 0xFF
        timer.add("frame", start)

        if key == ord(" "):
            key = cv.waitKey(0) & 0xFF  # paused until the next key
        if key in (ord("q"), 27):  # 27 is Esc
            break
        if key == ord("s"):
            save_snapshot(frame)
        if key == ord("v"):
            view = (view + 1) % len(VIEWS)
        if key == ord("g"):
            show_flat = not show_flat
            if not show_flat:
                cv.destroyAllWindows()

    source.release()
    cv.destroyAllWindows()
    print(f"median FPS {timer.fps():.1f} | {timer.summary()}")


if __name__ == "__main__":
    main()
