"""Task E experiments: distance, tilt, rotation, MIN_AREA, FPS on a video file.

Run: python -m experiments.robustness
"""
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from ar_wordsearch import grid, overlay, search, tracking, video
from tests.synthetic import camera_frame

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
WORDS = (ROOT / "words.txt").read_text().split()


def words_found(frame):
    """Detect, orient, read and search one still frame: number of words."""
    found = grid.detect_grid(frame)
    if found is None:
        return 0, None
    turned, matrix, confidence, candidates = search.find_orientation(
        found, video.to_gray(frame), WORDS)
    results = search.search_words(matrix, candidates, WORDS)
    count = 0
    for result in results:
        count += int(result["found"])
    return count, turned


def distance_limit(page):
    """Shrink the page until not all 8 words are found the first time."""
    smallest = None
    for scale in [0.40, 0.35, 0.30, 0.27, 0.24, 0.22, 0.20, 0.18, 0.16, 0.14, 0.12]:
        frame, corners = camera_frame(page, scale=scale)
        count, found = words_found(frame)
        cell = 104 * scale  # one cell is 104 pixels on the page
        print(f"scale {scale:.2f}  cell {cell:.0f}px  words {count}/8")
        if count < 8:
            break
        smallest = round(cell, 1)
    return smallest


def tilt_limit(page):
    """Lean the page away until not all 8 words are found."""
    largest = None
    for tilt in [0.0, 0.0006, 0.0012, 0.0018, 0.0024, 0.003, 0.0036, 0.0042]:
        frame, corners = camera_frame(page, scale=0.26, tilt=tilt)
        x = corners[:, 0]
        y = corners[:, 1]
        if x.min() < 0 or x.max() > 1280 or y.min() < 0 or y.max() > 720:
            break  # the grid left the picture: not a limit of the program
        count, found = words_found(frame)
        top = np.linalg.norm(corners[1] - corners[0])
        bottom = np.linalg.norm(corners[2] - corners[3])
        ratio = min(top, bottom) / max(top, bottom)
        print(f"tilt {tilt}  far edge / near edge {ratio:.2f}  words {count}/8")
        if count < 8:
            break
        largest = round(float(ratio), 2)
    return largest


def rotations(page):
    good = 0
    for angle in range(0, 360, 30):
        frame, corners = camera_frame(page, angle=angle)
        count, found = words_found(frame)
        good += int(count == 8)
    print(f"rotations with all words: {good}/12")
    return good


def make_video(page, path):
    """A sheet that moves for 4 seconds, then rests for 4 seconds (30 FPS)."""
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720))
    truths = []
    for i in range(240):
        step = min(i, 120)
        frame, corners = camera_frame(page, angle=step * 0.5, shift=(step, 0), tilt=0.00015)
        writer.write(frame)
        truths.append(corners)
    writer.release()
    return truths


def live_run(page):
    """The whole application loop on a video file, without windows."""
    path = RESULTS / "synthetic.avi"
    truths = make_video(page, path)
    source = video.VideoSource(path)
    timer = video.Timer()
    timer.samples = {}
    tracker = tracking.Tracker(WORDS)
    painter = overlay.Overlay()
    frame_ms = []
    errors = []
    detections_at_rest = 0
    for i in range(len(truths)):
        start = time.perf_counter()
        frame = source.read()
        if i == 150:
            before = tracker.detections
        tracker.update(frame)
        output = painter.draw(frame.copy(), tracker)
        overlay.add_status_bar(output, tracker, 0)
        frame_ms.append((time.perf_counter() - start) * 1000)
        if tracker.state == "TRACK":
            corners, distance = tracking.align_corners(tracker.grid.corners, truths[i])
            errors.append(distance)
    detections_at_rest = tracker.detections - before
    source.release()
    path.unlink()
    return {
        "median_fps": round(1000 / float(np.median(frame_ms)), 1),
        "slowest_frame_ms": round(max(frame_ms)),
        "detection_share_still": round(detections_at_rest / 90, 3),
        "median_corner_error_px": round(float(np.median(errors)), 2),
        "max_corner_error_px": round(float(max(errors)), 2),
        "frames_tracked": len(errors),
    }


def main():
    page = cv.imread(str(ROOT / "data/examples/example_1.png"))
    result = {
        "smallest_cell_px": distance_limit(page),
        "strongest_tilt_edge_ratio": tilt_limit(page),
        "rotations_all_words": rotations(page),
        "video": live_run(page),
    }
    print(result)
    (RESULTS / "robustness.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
