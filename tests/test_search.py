import cv2 as cv
import numpy as np

from ar_wordsearch import grid, search, video


def make_matrix(*rows):
    matrix = []
    for row in rows:
        matrix.append(list(row))
    return matrix


def sure_candidates(matrix):
    """Every cell read with full certainty."""
    candidates = []
    for row in matrix:
        candidates.append([])
        for letter in row:
            candidates[-1].append([(letter, 0.99)])
    return candidates


def test_eight_directions():
    for row_step, col_step in search.DIRECTIONS:
        matrix = []
        for row in range(7):
            matrix.append(["."] * 7)
        for i, letter in enumerate("WXYZ"):
            matrix[3 + row_step * i][3 + col_step * i] = letter
        cells = search.find_exact(matrix, "WXYZ")
        assert cells[0] == (3, 3)
        assert cells[-1] == (3 + 3 * row_step, 3 + 3 * col_step)


def test_missing_word_and_no_wrapping():
    matrix = make_matrix("ABC", "DEF", "GHI")
    assert search.find_exact(matrix, "CD") is None
    result = search.search_words(matrix, sure_candidates(matrix), ["ZZZ"])
    assert result[0]["found"] is False


def test_palindrome_is_one_result():
    matrix = make_matrix("LEVEL", "XXXXX")
    result = search.search_words(matrix, sure_candidates(matrix), ["LEVEL"])
    assert len(result) == 1 and len(result[0]["cells"]) == 5


def test_tolerant_uses_second_letter_of_a_doubtful_cell():
    matrix = make_matrix("OOLD", "XXXX")
    candidates = sure_candidates(matrix)
    candidates[0][0] = [("O", 0.66), ("G", 0.64), ("Q", 0.60)]
    result = search.search_words(matrix, candidates, ["GOLD"])[0]
    assert result["found"] and result["corrected"] == [(0, 0)]


def test_tolerant_never_changes_a_sure_cell():
    matrix = make_matrix("OOLD")
    candidates = sure_candidates(matrix)
    candidates[0][0] = [("O", 0.99), ("G", 0.40)]
    assert search.search_words(matrix, candidates, ["GOLD"])[0]["found"] is False


def test_short_words_get_one_mistake():
    assert search.allowed_mistakes("AB") == 0
    assert search.allowed_mistakes("EDGE") == 1
    assert search.allowed_mistakes("CAMERA") == 2


def test_orientation_is_found_from_any_side():
    words = open("words.txt").read().split()
    frame = cv.imread("data/examples/example_2.jpg")
    gray = video.to_gray(frame)
    found = grid.detect_grid(frame)
    for turns in range(4):
        start = grid.rotate_grid(found, gray, turns)
        turned, matrix, confidence, candidates = search.find_orientation(start, gray, words)
        assert "".join(matrix[0]) == "MQLEXVGIOCAH"
        assert search.count_found(matrix, words) == 8


def test_rotate_grid_not_square():
    gray = np.full((600, 900), 255, np.uint8)
    corners = np.array([[100, 100], [700, 100], [700, 400], [100, 400]], np.float32)
    warped, H = grid.flatten(gray, corners, 16 * grid.CELL, 8 * grid.CELL)
    flat = grid.Grid(corners, H, 8, 16, warped)
    turned = grid.rotate_grid(flat, gray, 1)
    assert (turned.rows, turned.cols) == (16, 8)
    # after a quarter turn the old top right corner is the new top left one
    assert np.allclose(turned.corners[0], [700, 100])
    x, y = turned.cell_center(0, 0)
    assert 650 < x < 700 and 100 < y < 150


def test_start_cell_and_direction():
    matrix = [list("TAC"), list("XXX")]
    result = search.search_words(matrix, None, ["CAT"])[0]
    assert result["start"] == (0, 2) and result["direction"] == (0, -1)
