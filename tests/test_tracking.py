import cv2 as cv
import numpy as np
import pytest

from ar_wordsearch import grid, tracking
from tests.synthetic import camera_frame

WORDS = open("words.txt").read().split()
PAGE = cv.imread("data/examples/example_1.png")
BACKGROUND = np.full((720, 1280, 3), (110, 120, 130), np.uint8)


def locked_tracker(frame):
    tracker = tracking.Tracker(WORDS)
    for i in range(15):
        tracker.update(frame)
    assert tracker.state == "TRACK"
    return tracker


def found_count(tracker):
    count = 0
    for result in tracker.results:
        count += int(result["found"])
    return count


def test_states_in_order():
    frame, corners = camera_frame(PAGE)
    tracker = tracking.Tracker(WORDS)
    seen = []
    for i in range(15):
        tracker.update(frame)
        if len(seen) == 0 or seen[-1] != tracker.state:
            seen.append(tracker.state)
    assert seen == ["LOCK", "READ", "TRACK"]
    assert found_count(tracker) == 8


def test_follows_movement_without_reading_again():
    frame, corners = camera_frame(PAGE)
    tracker = locked_tracker(frame)
    results = tracker.results
    for i in range(1, 40):
        frame, corners = camera_frame(PAGE, angle=i, shift=(i * 3, i))
        tracker.update(frame)
        assert tracker.state == "TRACK"
    ordered, distance = tracking.align_corners(tracker.grid.corners, corners)
    assert distance < 6
    assert tracker.results is results  # the same object: no new search


def test_detection_is_rare_on_a_still_scene():
    frame, corners = camera_frame(PAGE)
    tracker = locked_tracker(frame)
    before = tracker.detections
    for i in range(90):
        tracker.update(frame)
    assert tracker.detections - before <= 0.2 * 90


def test_lost_then_hidden_then_found_again():
    frame, corners = camera_frame(PAGE)
    tracker = locked_tracker(frame)
    results = tracker.results
    tracker.update(BACKGROUND)
    assert tracker.state == "LOST" and tracker.visible()  # held for a moment
    for i in range(tracking.HOLD_FRAMES + 2):
        tracker.update(BACKGROUND)
    assert tracker.state == "SEARCH" and not tracker.visible()
    tracker.update(frame)
    assert tracker.state == "TRACK" and tracker.results is results


def test_hand_covers_cells_but_tracking_continues():
    frame, corners = camera_frame(PAGE)
    tracker = locked_tracker(frame)
    covered = frame.copy()
    x, y = tracker.grid.cell_center(2, 2)
    cv.circle(covered, (int(x), int(y)), 50, (90, 130, 190), -1)
    for i in range(9):
        tracker.update(covered)
    assert tracker.state == "TRACK"
    assert tracker.covered[2, 2] and not tracker.covered[8, 8]
    assert tracker.covered.sum() < 20


def test_another_sheet_is_read_again():
    frame, corners = camera_frame(PAGE)
    tracker = locked_tracker(frame)
    other = cv.resize(cv.imread("data/examples/example_2.jpg"), (960, 720))
    for i in range(30):
        tracker.update(other)
    assert tracker.state == "TRACK"
    assert (tracker.grid.rows, tracker.grid.cols) == (12, 12)
    assert found_count(tracker) == 8


def test_vote_takes_the_most_frequent_letter():
    def read(letter):
        return ([[letter]], [[0.9]], [[[(letter, 0.9)]]])
    matrix, confidence, candidates = tracking.vote([read("O"), read("Q"), read("O")])
    assert matrix == [["O"]]
    assert candidates[0][0][0][0] == "O" and candidates[0][0][1][0] == "Q"
    assert confidence[0][0] == pytest.approx(0.6)


def test_reset():
    frame, corners = camera_frame(PAGE)
    tracker = locked_tracker(frame)
    tracker.reset()
    assert tracker.state == "SEARCH" and tracker.results == []


def test_interrupted_new_sheet_does_not_leave_an_empty_solution():
    frame, corners = camera_frame(PAGE)
    tracker = locked_tracker(frame)
    other = cv.resize(cv.imread("data/examples/example_2.jpg"), (960, 720))
    for i in range(30):
        tracker.update(other)
        if tracker.state == "LOCK":
            break
    assert tracker.state == "LOCK"  # the new sheet is not read yet
    tracker.update(BACKGROUND)
    for i in range(15):
        tracker.update(frame)  # the first sheet comes back
    assert tracker.visible() and found_count(tracker) == 8
