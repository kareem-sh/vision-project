import cv2 as cv
import numpy as np

from ar_wordsearch import grid, letters


def check_sheet(image_name, truth_name):
    found = grid.detect_grid(cv.imread("data/examples/" + image_name))
    matrix, confidence, candidates = letters.read_grid(found)
    truth = open("data/ground_truth/" + truth_name).read().split()
    for row in range(found.rows):
        assert "".join(matrix[row]) == truth[row]


def test_reads_example_sheets():
    check_sheet("example_1.png", "example_1.txt")
    check_sheet("example_2.jpg", "example_2.txt")


def test_font_not_used_as_template():
    strip = cv.imread("data/test_fonts/tahoma_bold.png", cv.IMREAD_GRAYSCALE)
    for i, letter in enumerate(letters.LETTERS):
        assert letters.read_cell(strip[:, i * 64:(i + 1) * 64])[0][0] == letter


def test_three_different_candidates_best_first():
    strip = cv.imread("data/templates/arial.png", cv.IMREAD_GRAYSCALE)
    best = letters.read_cell(strip[:, 0:64])  # the letter A
    assert len(best) == 3
    assert best[0][0] == "A"
    names = [best[0][0], best[1][0], best[2][0]]
    assert len(set(names)) == 3
    assert best[0][1] >= best[1][1] >= best[2][1]


def test_empty_cell():
    assert letters.read_cell(np.full((64, 64), 250, np.uint8)) == [("?", 0.0)]


def test_dot_product_equals_match_template():
    strip = cv.imread("data/templates/arial.png", cv.IMREAD_GRAYSCALE)
    first = letters.normalize_letter(strip[:, 0:64])
    second = letters.normalize_letter(strip[:, 64:128])
    opencv = cv.matchTemplate(first, second, cv.TM_CCOEFF_NORMED)[0, 0]
    ours = letters.as_unit_vector(first) @ letters.as_unit_vector(second)
    assert abs(opencv - ours) < 0.001


def test_holes():
    strip = cv.imread("data/templates/arial_bold.png", cv.IMREAD_GRAYSCALE)
    for letter, holes in [("B", 2), ("O", 1), ("C", 0)]:
        i = letters.LETTERS.index(letter)
        picture = letters.normalize_letter(strip[:, i * 64:(i + 1) * 64])
        ink = np.where(picture > 127, 255, 0).astype(np.uint8)
        assert letters.count_holes(ink) == holes
