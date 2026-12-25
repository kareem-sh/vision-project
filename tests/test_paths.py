import random
import time

from ar_wordsearch import paths


def make_matrix(*rows):
    matrix = []
    for row in rows:
        matrix.append(list(row))
    return matrix


def test_word_that_turns():
    matrix = make_matrix("CAX", "XXM", "AXE", "XRX")
    found = paths.find_paths(matrix, ["CAMERA"])["CAMERA"]
    assert found == [[(0, 0), (0, 1), (1, 2), (2, 2), (3, 1), (2, 0)]]


def test_a_cell_is_not_used_twice():
    matrix = make_matrix("AB")
    assert paths.find_paths(matrix, ["ABA"])["ABA"] == []


def test_all_ways_are_returned_straightest_first():
    matrix = make_matrix("ABC", "XBX")
    result = paths.search_words(matrix, ["ABC"])[0]
    assert len(result["paths"]) == 2
    assert paths.count_turns(result["cells"]) == 0
    result = paths.show_next_path([result])[0]
    assert result["cells"] == [(0, 0), (1, 1), (0, 2)]


def test_words_sharing_a_start_and_missing_word():
    matrix = make_matrix("CAT", "XXR")
    found = paths.find_paths(matrix, ["CAT", "CAR", "CAB"])
    assert len(found["CAT"]) == 1 and len(found["CAR"]) == 1 and found["CAB"] == []


def test_big_grid_is_fast_enough():
    random.seed(1)
    matrix = []
    for row in range(16):
        matrix.append([])
        for col in range(16):
            matrix[row].append(random.choice("ABCDE"))  # few letters: many paths
    words = ["ABCDEABC", "AAAAAAAA", "EDCBAEDC", "ABABABAB", "CCDDEEAA",
             "BCDEBCDE", "DADADADA", "EEEEEEEE", "ACEACEAC", "BDBDBDBD"]
    start = time.perf_counter()
    paths.find_paths(matrix, words)
    assert time.perf_counter() - start < 0.5
