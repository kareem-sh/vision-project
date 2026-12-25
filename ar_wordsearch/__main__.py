"""The live loop that connects all the stages.

Run: python -m ar_wordsearch --source 0 --words words.txt
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from . import overlay, paths, tracking, video

WINDOW = "AR Word Search"
VIEWS = ("color", "otsu", "adaptive")
SNAPSHOTS = Path("snapshots")


def load_words(path):
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    words = []
    for line in lines:
        word = "".join(line.split()).upper()  # "ice cream" -> ICECREAM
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


def draw_debug(image, tracker):
    """Grid outline, tracked points and the letter read in every cell."""
    if tracker.grid is None or tracker.state == "SEARCH":
        return
    cv.polylines(image, [tracker.grid.corners.astype(np.int32)], True, (0, 0, 255), 2)
    if tracker.points is not None:
        for x, y in tracker.points:
            cv.circle(image, (int(x), int(y)), 2, (0, 255, 255), -1)
    for row in range(tracker.grid.rows):
        for col in range(tracker.grid.cols):
            x, y = tracker.grid.cell_center(row, col)
            text = "."
            if len(tracker.results) > 0:
                text = tracker.letters[row][col]
            cv.putText(image, text, (int(x), int(y)), cv.FONT_HERSHEY_SIMPLEX, 0.5,
                       (0, 140, 0), 2)


def show(image):
    # shrunk for display only; processing uses the full frame
    scale = min(1, 1280 / image.shape[1], 800 / image.shape[0])
    if scale < 1:  # do not waste time on a resize that changes nothing
        image = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    cv.imshow(WINDOW, image)


def save_snapshot(frame, output, tracker):
    """The clean frame, the picture on screen, and what was read (JSON)."""
    SNAPSHOTS.mkdir(exist_ok=True)
    name = f"snapshot_{int(time.time() * 1000)}"
    cv.imwrite(str(SNAPSHOTS / f"{name}.png"), frame)
    cv.imwrite(str(SNAPSHOTS / f"{name}_solved.png"), output)

    rows = []
    found = []
    corrected = []
    if len(tracker.results) > 0:
        for row in tracker.letters:
            rows.append("".join(row))
    for result in tracker.results:
        if result["found"]:
            found.append(result["word"])
        if len(result["corrected"]) > 0:
            corrected.append(result["word"])
    places = {}  # word -> its cells (row, column), the first one is the start
    for result in tracker.results:
        if result["found"]:
            places[result["word"]] = result["cells"]
    data = {"letters": rows, "found": found, "corrected": corrected, "cells": places}
    (SNAPSHOTS / f"{name}.json").write_text(json.dumps(data, indent=2))
    print(f"saved {SNAPSHOTS / name}")


def main():
    parser = argparse.ArgumentParser(prog="ar_wordsearch")
    parser.add_argument("--source", default="0",
                        help="camera index, video file, image or image folder")
    parser.add_argument("--words", default="words.txt", help="one word per line")
    parser.add_argument("--mirror", action="store_true",
                        help="flip the frame, for webcams that show a mirror image")
    parser.add_argument("--debug", action="store_true", help="show grid, points and letters")
    parser.add_argument("--wasla", action="store_true",
                        help="bonus B2: words may turn, key n shows other paths")
    args = parser.parse_args()

    try:
        words = load_words(args.words)
    except (OSError, UnicodeError) as error:
        sys.exit(f"cannot read the words file: {error}")
    if len(words) == 0:
        sys.exit("the words file is empty")
    print("words:", ", ".join(words))
    print("keys: q/Esc quit | space pause | s snapshot | r reset | d debug | v view | g flat grid | n next path (--wasla)")
    source = video.VideoSource(args.source)
    timer = video.Timer()
    tracker = tracking.Tracker(words, args.wasla)
    painter = overlay.Overlay()
    debug = args.debug
    view = 0
    show_flat = False

    while True:
        start = time.perf_counter()
        frame = source.read()
        if frame is None:
            break
        if args.mirror:  # before everything else: mirrored letters cannot be read
            frame = cv.flip(frame, 1)
        timer.add("capture", start)

        track_start = time.perf_counter()
        tracker.update(frame)
        timer.add("track", track_start)

        draw_start = time.perf_counter()
        output = apply_view(frame, VIEWS[view]).copy()  # never draw on the frame
        painter.draw(output, tracker)
        if debug:
            draw_debug(output, tracker)
        output = overlay.add_status_bar(output, tracker, timer.fps(), timer.summary())
        timer.add("draw", draw_start)

        if show_flat and tracker.grid is not None:
            cv.imshow("Flat grid", tracker.flat_view(video.to_gray(frame)))
        show(output)
        key = cv.pollKey() & 0xFF  # updates the window without waiting
        timer.add("frame", start)
        if cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:
            break  # the window was closed with the X button

        if key == ord(" "):
            key = cv.waitKey(0) & 0xFF  # paused until the next key
        if key in (ord("q"), 27):  # 27 is Esc
            break
        if key == ord("s"):
            save_snapshot(frame, output, tracker)
        if key == ord("r"):
            tracker.reset()
        if key == ord("d"):
            debug = not debug
        if key == ord("v"):
            view = (view + 1) % len(VIEWS)
        if key == ord("n") and args.wasla:
            tracker.results = paths.show_next_path(tracker.results)
        if key == ord("g"):
            show_flat = not show_flat
            if not show_flat:
                cv.destroyAllWindows()

    source.release()
    cv.destroyAllWindows()
    if tracker.frames == 0:
        sys.exit("no frame could be read from the source")
    print(f"median FPS {timer.fps():.1f} | {timer.summary()}")
    if tracker.frames > 0:
        share = 100 * tracker.detections / tracker.frames
        print(f"full detection on {share:.0f}% of {tracker.frames} frames")


if __name__ == "__main__":
    main()
