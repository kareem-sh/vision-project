import cv2 as cv
import numpy as np
import pytest

from ar_wordsearch.grid import CELL, detect_grid

PAGE = "data/examples/example_1.png"
# inner edge of the frame on that page
TRUE_CORNERS = np.array([[100, 250], [1140, 250], [1140, 1290], [100, 1290]], np.float32)


def corner_error(found, truth):
    """Worst distance from a true corner to the nearest found one."""
    worst = 0
    for point in truth:
        worst = max(worst, np.linalg.norm(found - point, axis=1).min())
    return worst


def make_sheet(rows, cols):
    page = np.full((rows * 60 + 200, cols * 60 + 200), 255, np.uint8)
    cv.rectangle(page, (96, 96), (103 + cols * 60, 103 + rows * 60), 0, 8)
    rng = np.random.default_rng(1)
    for r in range(rows):
        for c in range(cols):
            letter = chr(ord("A") + int(rng.integers(26)))
            origin = (100 + c * 60 + 18, 100 + r * 60 + 42)
            cv.putText(page, letter, origin, cv.FONT_HERSHEY_SIMPLEX, 1, 0, 3)
    return page


def check_sheet(path, size):
    grid = detect_grid(cv.imread(path))
    assert (grid.rows, grid.cols) == (size, size)
    assert grid.warped.shape == (size * CELL, size * CELL)


def test_example_sheets():
    check_sheet(PAGE, 10)
    check_sheet("data/examples/example_2.jpg", 12)


def check_rotated_page(angle):
    page = cv.imread(PAGE, cv.IMREAD_GRAYSCALE)
    height, width = page.shape
    turn = np.eye(3)
    turn[:2] = cv.getRotationMatrix2D((width / 2, height / 2), angle, 0.5)
    tilt = np.array([[1, 0, 0], [0, 1, 0], [0.00012, 0.00008, 1]])
    shift = np.array([[1, 0, 400], [0, 1, 300], [0, 0, 1]])
    center = np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1]])
    back = np.array([[1, 0, width / 2], [0, 1, height / 2], [0, 0, 1]])
    M = shift @ back @ tilt @ center @ turn
    size = (width + 800, height + 600)
    frame = cv.warpPerspective(page, M, size, borderValue=120)
    truth = cv.perspectiveTransform(TRUE_CORNERS.reshape(-1, 1, 2), M).reshape(4, 2)

    grid = detect_grid(frame)
    assert (grid.rows, grid.cols) == (10, 10)
    assert corner_error(grid.corners, truth) < 2


def test_rotated_and_tilted_page():
    for angle in [0, 20, 45, 90, 180]:
        check_rotated_page(angle)


def test_grid_does_not_have_to_be_square():
    grid = detect_grid(make_sheet(8, 16))
    assert (grid.rows, grid.cols) == (8, 16)


def test_cell_map():
    grid = detect_grid(cv.imread(PAGE))
    x, y = grid.cell_center(0, 0)
    assert x == pytest.approx(152, abs=3) and y == pytest.approx(302, abs=3)
    assert len(grid.neighbors(0, 0)) == 3
    assert len(grid.neighbors(5, 5)) == 8


def test_no_grid():
    assert detect_grid(np.full((720, 1280, 3), 255, np.uint8)) is None
    page = cv.imread(PAGE)
    page[230:1320] = 255  # erase the grid, keep the title and the word list
    assert detect_grid(page) is None
