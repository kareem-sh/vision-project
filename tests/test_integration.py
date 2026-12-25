"""All tasks together: video source -> grid -> letters -> search -> tracking -> overlay."""
import subprocess
import sys

import cv2 as cv
import numpy as np

from ar_wordsearch import overlay, search, tracking, video
from tests.synthetic import camera_frame

WORDS = open("words.txt").read().split()


def run(source):
    """The same steps as the live loop, without windows."""
    tracker = tracking.Tracker(WORDS)
    painter = overlay.Overlay()
    output = None
    frame = source.read()
    while frame is not None:
        tracker.update(frame)
        output = painter.draw(frame.copy(), tracker)
        output = overlay.add_status_bar(output, tracker, 30.0)
        last = frame
        frame = source.read()
    source.release()
    return tracker, last, output


def found_words(tracker):
    words = []
    for result in tracker.results:
        if result["found"]:
            words.append(result["word"])
    return words


def check_example(name, size):
    tracker, frame, output = run(video.VideoSource("data/examples/" + name, hold=20))
    assert tracker.state == "TRACK"
    assert (tracker.grid.rows, tracker.grid.cols) == (size, size)
    # the official solutions: everything except ROBOT
    assert found_words(tracker) == WORDS[:-1]
    assert output.shape[0] == frame.shape[0] + overlay.BAR_HEIGHT


def test_example_1_solved():
    check_example("example_1.png", 10)


def test_example_2_solved():
    check_example("example_2.jpg", 12)


def test_lines_are_drawn_on_the_word_cells():
    tracker, frame, output = run(video.VideoSource("data/examples/example_2.jpg", hold=20))
    first = tracker.results[0]  # CAMERA
    for row, col in first["cells"]:
        x, y = tracker.grid.cell_center(row, col)
        before = frame[int(y), int(x)].astype(int)
        after = output[int(y), int(x)].astype(int)
        assert np.abs(before - after).sum() > 40
    # a cell that belongs to no word stays untouched
    x, y = tracker.grid.cell_center(0, 0)
    assert np.array_equal(frame[int(y), int(x)], output[int(y), int(x)])


def test_video_file_with_a_rotating_sheet(tmp_path):
    page = cv.imread("data/examples/example_1.png")
    path = str(tmp_path / "turn.avi")
    writer = cv.VideoWriter(path, cv.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720))
    for i in range(60):
        frame, corners = camera_frame(page, angle=200 + max(0, i - 15), tilt=0.0002)
        writer.write(frame)
    writer.release()

    tracker, last, output = run(video.VideoSource(path))
    assert found_words(tracker) == WORDS[:-1]
    ordered, distance = tracking.align_corners(tracker.grid.corners, corners)
    assert distance < 6


def test_mirrored_sheet_needs_the_flip():
    frame = cv.imread("data/examples/example_2.jpg")
    mirrored = cv.flip(frame, 1)
    for image, expected in [(cv.flip(mirrored, 1), 8), (mirrored, 0)]:
        tracker = tracking.Tracker(WORDS)
        for i in range(12):
            tracker.update(image)
        exact = 0
        for result in tracker.results:
            exact += int(result["found"] and len(result["corrected"]) == 0)
        if expected == 8:
            assert exact == 8
        else:
            assert exact < 3


def test_application_command_runs(tmp_path):
    command = [sys.executable, "-m", "ar_wordsearch", "--help"]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0
    for option in ["--source", "--words", "--mirror", "--debug"]:
        assert option in done.stdout
