"""A simulated hand held webcam: shake, blur, noise, light changes, a hand.

Frames "arrive" 30 times a second. A frame the program is too slow for is lost,
like with a real camera. Each frame is stored as JPEG and decoded in the loop,
like an MJPG webcam.

Run: python -m experiments.simulate_camera
(first: python tools/make_sheets.py is not needed, the sheets are in data/sheets)
"""
import json
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from ar_wordsearch import overlay, tracking

ROOT = Path(__file__).resolve().parent.parent
FPS = 30
CELL = 64
MARGIN = 90
TOP = 160


def true_corners(rows, cols):
    """Inner corners of the grid frame on a generated sheet."""
    left = MARGIN - 2
    top = TOP - 2
    right = MARGIN + cols * CELL + 1
    bottom = TOP + rows * CELL + 1
    return np.array([[left, top], [right, top], [right, bottom], [left, bottom]], np.float32)


def pose(page, angle, height, x, y, tilt):
    page_height, page_width = page.shape[:2]
    center = np.array([[1, 0, -page_width / 2], [0, 1, -page_height / 2], [0, 0, 1]])
    turn = np.eye(3)
    turn[:2] = cv.getRotationMatrix2D((0, 0), angle, height / page_height)
    lean = np.array([[1, 0, 0], [0, 1, 0], [tilt, tilt / 2, 1]])
    place = np.array([[1, 0, 640 + x], [0, 1, 360 + y], [0, 0, 1]])
    return place @ lean @ turn @ center


def make_frames(page, rows, cols, shake, seed):
    """20 seconds. Returns JPEG frames, true corners and what happens in each."""
    rng = np.random.default_rng(seed)
    # a cluttered table behind the sheet
    table = np.full((720, 1280, 3), (90, 115, 140), np.uint8)
    for i in range(25):
        x, y = int(rng.integers(0, 1280)), int(rng.integers(0, 720))
        color = [int(v) for v in rng.integers(30, 220, 3)]
        cv.rectangle(table, (x, y), (x + int(rng.integers(20, 160)), y + int(rng.integers(10, 90))), color, -1)

    drift = np.zeros(5)  # angle, x, y, height, tilt: a smooth random walk
    speed = np.zeros(5)
    frames, corners, events = [], [], []
    last_center = None
    for i in range(600):
        speed = 0.85 * speed + rng.normal(0, 1, 5) * np.array([0.25, 1.6, 1.2, 0.8, 0.000006]) * shake
        drift = 0.98 * drift + speed
        M = pose(page, 6 + drift[0], 640 + drift[3], drift[1], drift[2], 0.00012 + drift[4])
        frame = table.copy()
        cv.warpPerspective(page, M, (1280, 720), dst=frame, borderMode=cv.BORDER_TRANSPARENT)
        true = cv.perspectiveTransform(true_corners(rows, cols).reshape(-1, 1, 2), M).reshape(4, 2)

        event = "normal"
        if 240 <= i < 330:  # a hand passes over the sheet
            event = "hand"
            cv.ellipse(frame, (int(330 + (i - 240) * 7), 370), (100, 70), 25, 0, 360, (110, 150, 200), -1)
        if 390 <= i < 450:  # the sheet is taken away
            event = "away"
            frame = table.copy()

        # motion blur grows with the movement of the sheet
        center = true.mean(axis=0)
        if last_center is not None:
            move = center - last_center
            length = int(np.linalg.norm(move))
            if length >= 3:
                size = min(length, 9) | 1
                kernel = np.zeros((size, size), np.float32)
                direction = move / np.linalg.norm(move) * (size // 2)
                middle = np.array([size // 2, size // 2])
                cv.line(kernel, (middle - direction).astype(int).tolist(),
                        (middle + direction).astype(int).tolist(), 1.0, 1)
                frame = cv.filter2D(frame, -1, kernel / kernel.sum())
        last_center = center

        light = 0.85 + 0.15 * np.sin(i / 90)
        shade = np.linspace(1.0, 0.75, 1280, dtype=np.float32)[None, :, None]
        frame = frame * shade * light + rng.normal(0, 4, (720, 1280, 1))
        frame = cv.GaussianBlur(np.clip(frame, 0, 255).astype(np.uint8), (3, 3), 0.7)
        ok, data = cv.imencode(".jpg", frame, [cv.IMWRITE_JPEG_QUALITY, 85])
        frames.append(data)
        corners.append(true)
        events.append(event)
    return frames, corners, events


def corner_error(found, true):
    ordered, distance = tracking.align_corners(found, true)
    return distance


def play(name, shake, seed=1):
    page = cv.imread(str(ROOT / "data" / "sheets" / f"{name}.png"))
    words = (ROOT / "data" / "sheets" / f"{name}_words.txt").read_text().split()
    rows = len((ROOT / "data" / "sheets" / f"{name}_letters.txt").read_text().split())
    cols = (page.shape[1] - 2 * MARGIN) // CELL
    frames, corners, events = make_frames(page, rows, cols, shake, seed)

    tracker = tracking.Tracker(words)
    painter = overlay.Overlay()
    times, errors = [], []
    first_solution = None
    expected = words[:-1]  # the last word of every list is not in the grid
    with_sheet = correct = shown_without_sheet = 0
    start = time.perf_counter()
    index = -1
    while True:
        now = int((time.perf_counter() - start) * FPS)
        if now <= index:  # the next frame has not arrived yet
            time.sleep(0.001)
            continue
        index = now
        if index >= len(frames):
            break
        begin = time.perf_counter()
        frame = cv.imdecode(frames[index], cv.IMREAD_COLOR)
        tracker.update(frame)
        output = painter.draw(frame.copy(), tracker)
        output = overlay.add_status_bar(output, tracker, FPS)
        cv.imshow("simulation", output)
        cv.pollKey()
        times.append(1000 * (time.perf_counter() - begin))

        visible = tracker.visible()
        if events[index] == "away":
            shown_without_sheet += int(visible)
            continue
        with_sheet += 1
        if not visible:
            continue
        error = corner_error(tracker.grid.corners, corners[index])
        found = [r["word"] for r in tracker.results if r["found"]]
        errors.append(error)
        if found == expected and error < 25:
            correct += 1
            if first_solution is None:
                first_solution = index / FPS
    cv.destroyAllWindows()

    return {"sheet": name, "shake": shake,
            "processed_frames": len(times), "lost_frames_percent": round(100 * (1 - len(times) / len(frames)), 1),
            "median_ms": round(float(np.median(times)), 1), "p95_ms": round(float(np.percentile(times, 95)), 1),
            "worst_ms": round(float(max(times)), 1),
            "first_correct_solution_s": first_solution,
            "correct_solution_percent": round(100 * correct / with_sheet, 1),
            "median_corner_error_px": None if not errors else round(float(np.median(errors)), 1),
            "frames_drawn_without_sheet": shown_without_sheet,
            "full_detection_percent": round(100 * tracker.detections / tracker.frames, 1)}


def main():
    results = []
    for name in ["animals_8x8", "space_14x14"]:
        for label, shake in [("still", 0.15), ("hand held", 1.0), ("shaky", 2.0)]:
            result = play(name, shake)
            result["shake"] = label
            results.append(result)
            print(json.dumps(result), flush=True)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
