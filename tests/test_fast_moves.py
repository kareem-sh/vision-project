"""The sheet moves fast or a hand covers part of it."""
import cv2 as cv
import numpy as np

from ar_wordsearch import tracking

PAGE = cv.imread("data/sheets/space_14x14.png")
WORDS = open("data/sheets/space_14x14_words.txt").read().split()


def view(shift):
    """The page seen straight, moved `shift` pixels to the right.

    Returns (frame, left edge of the grid in the frame, size of one cell).
    """
    scale = 660 / PAGE.shape[0]
    M = np.array([[scale, 0, 350 + shift], [0, scale, 30]], np.float32)
    frame = cv.warpAffine(PAGE, M, (1280, 720), borderValue=(110, 120, 130))
    return frame, 350 + shift + scale * 88, scale * 64


def solved_tracker():
    tracker = tracking.Tracker(WORDS)
    for i in range(14):
        tracker.update(view(0)[0])
    assert tracker.state == "TRACK"
    return tracker


def test_a_jump_of_one_cell_does_not_shift_the_drawing():
    # the letters repeat: optical flow alone can settle on the next column
    tracker = solved_tracker()
    cell = view(0)[2]
    for shift in [cell, 2 * cell, cell, 0, cell]:
        frame, left, size = view(shift)
        for i in range(3):
            tracker.update(frame)
        assert tracker.visible()
        assert abs(tracker.grid.corners[:, 0].min() - left) < 8


def test_a_quarter_of_the_cells_covered():
    tracker = solved_tracker()
    frame, left, size = view(0)
    top = 30 + 660 / PAGE.shape[0] * 158
    covered = frame.copy()
    # 7 x 7 of the 14 x 14 cells, in the middle
    cv.rectangle(covered, (int(left + 3.5 * size), int(top + 3.5 * size)),
                 (int(left + 10.5 * size), int(top + 10.5 * size)), (110, 150, 200), -1)
    for i in range(30):
        tracker.update(covered)
    assert tracker.state == "TRACK"
    assert 0.2 < tracker.covered.mean() < 0.4
    assert abs(tracker.grid.corners[:, 0].min() - left) < 8
