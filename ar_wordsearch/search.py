"""Task D: find the words in the letter matrix, and find which way is up."""
from . import grid, letters, paths

# (row step, column step): the eight directions
DIRECTIONS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
SURE_SCORE = 0.70   # a lower score means the cell was read with doubt
SURE_MARGIN = 0.08  # so does a second letter this close to the first


def word_cells(rows, cols, row, col, direction, length):
    """The cells of a word starting at (row, col), or None if it leaves the grid."""
    row_step, col_step = direction
    end_row = row + row_step * (length - 1)
    end_col = col + col_step * (length - 1)
    if not (0 <= end_row < rows and 0 <= end_col < cols):
        return None
    cells = []
    for i in range(length):
        cells.append((row + row_step * i, col + col_step * i))
    return cells


def all_lines(matrix, length, first_letter=None):
    """Every straight line of `length` cells, or only those starting with first_letter."""
    rows = len(matrix)
    cols = len(matrix[0])
    lines = []
    for row in range(rows):
        for col in range(cols):
            if first_letter is not None and matrix[row][col] != first_letter:
                continue  # no need to build lines that cannot match
            for direction in DIRECTIONS:
                cells = word_cells(rows, cols, row, col, direction, length)
                if cells is not None:
                    lines.append(cells)
    return lines


def find_exact(matrix, word):
    """Cells of the first place where the word is written, or None."""
    for cells in all_lines(matrix, len(word), word[0]):
        matches = True
        for i in range(len(word)):
            row, col = cells[i]
            if matrix[row][col] != word[i]:
                matches = False
                break
        if matches:
            return cells
    return None


def is_doubtful(cell_candidates):
    best_score = cell_candidates[0][1]
    if best_score < SURE_SCORE:
        return True
    if len(cell_candidates) > 1 and best_score - cell_candidates[1][1] < SURE_MARGIN:
        return True
    return False


def allowed_mistakes(word):
    if len(word) <= 2:
        return 0
    if len(word) <= 4:
        return 1
    return 2


def find_tolerant(matrix, candidates, word):
    """Like find_exact, but a few doubtful cells may use their 2nd or 3rd letter.

    Returns (cells, corrected cells) or (None, []).
    """
    best_cells = None
    best_corrected = []
    best_key = None
    for cells in all_lines(matrix, len(word)):
        corrected = []
        score_sum = 0.0
        possible = True
        for i in range(len(word)):
            row, col = cells[i]
            scores = dict(candidates[row][col])  # letter -> score
            if matrix[row][col] == word[i]:
                score_sum += scores.get(word[i], 0.0)
            elif word[i] in scores and is_doubtful(candidates[row][col]):
                score_sum += scores[word[i]]
                corrected.append((row, col))
            else:
                possible = False
                break
            if len(corrected) > allowed_mistakes(word):
                possible = False
                break
        if not possible:
            continue
        key = (len(corrected), -score_sum)  # fewest corrections, then best scores
        if best_key is None or key < best_key:
            best_cells = cells
            best_corrected = corrected
            best_key = key
    return best_cells, best_corrected


def start_and_direction(cells):
    """The first cell of a word and its (row step, column step)."""
    if len(cells) == 0:
        return None, None
    if len(cells) == 1:
        return cells[0], (0, 0)
    step = (cells[1][0] - cells[0][0], cells[1][1] - cells[0][1])
    return cells[0], step


def search_words(matrix, candidates, words):
    """One result per word: word, found, start, direction, cells, corrected."""
    results = []
    for word in words:
        cells = find_exact(matrix, word)
        corrected = []
        if cells is None and candidates is not None:
            cells, corrected = find_tolerant(matrix, candidates, word)
        if cells is None:
            results.append({"word": word, "found": False, "cells": [], "corrected": []})
        else:
            results.append({"word": word, "found": True, "cells": cells,
                            "corrected": corrected})
    for result in results:
        result["start"], result["direction"] = start_and_direction(result["cells"])
    return results


def count_found(matrix, words):
    """How many words are written exactly. Used to choose the orientation."""
    found = 0
    for word in words:
        if find_exact(matrix, word) is not None:
            found += 1
    return found


def read_turn(found, gray, turns, words, wasla=False):
    """Read the grid turned by `turns` quarter turns.

    Returns (key, turns, (letters, confidence, candidates)).
    A bigger key is a better turn: most words, then the highest mean confidence.
    """
    turned = grid.rotate_grid(found, gray, turns)
    matrix, confidence, candidates = letters.read_grid(turned)
    total = 0.0
    for row in confidence:
        total += sum(row)
    mean = total / (turned.rows * turned.cols)
    if wasla:  # turning words are not straight lines: count them as paths
        number = 0
        for result in paths.search_words(matrix, words):
            if result["found"]:
                number += 1
    else:
        number = count_found(matrix, words)
    key = (number, mean)
    return key, turns, (matrix, confidence, candidates)


def best_turn(tries):
    """The result of read_turn with the biggest key."""
    best = tries[0]
    for item in tries:
        if item[0] > best[0]:
            best = item
    return best


def find_orientation(found, gray, words, wasla=False):
    """Read the grid turned 0, 90, 180 and 270 degrees and keep the best one.

    Returns (turned grid, letters, confidence, candidates).
    """
    tries = []
    for turns in range(4):
        tries.append(read_turn(found, gray, turns, words, wasla))
    key, turns, reading = best_turn(tries)
    matrix, confidence, candidates = reading
    return grid.rotate_grid(found, gray, turns), matrix, confidence, candidates
