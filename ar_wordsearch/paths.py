"""Bonus B2 (Wasla): a word may turn, each letter a neighbour of the one before."""


def build_trie(words):
    """A tree of letters. Words with the same start share the same branches.

    CAT and CAR become: {"C": {"A": {"T": {"word": "CAT"}, "R": {"word": "CAR"}}}}
    """
    trie = {}
    for word in words:
        node = trie
        for letter in word:
            if letter not in node:
                node[letter] = {}
            node = node[letter]
        node["word"] = word  # a word ends here
    return trie


def extend_path(matrix, row, col, node, path, found):
    """Try to continue the path with the cell (row, col). This is backtracking."""
    letter = matrix[row][col]
    if letter not in node:
        return  # no word continues with this letter: stop early
    if (row, col) in path:
        return  # a cell is used only once in a path

    node = node[letter]
    path.append((row, col))
    if "word" in node:
        found[node["word"]].append(list(path))  # copy, the path keeps changing

    for row_step in [-1, 0, 1]:
        for col_step in [-1, 0, 1]:
            next_row = row + row_step
            next_col = col + col_step
            inside = 0 <= next_row < len(matrix) and 0 <= next_col < len(matrix[0])
            if inside:  # the cell itself is refused because it is in the path
                extend_path(matrix, next_row, next_col, node, path, found)

    path.pop()  # go back one step and let another cell be tried


def find_paths(matrix, words):
    """{word: list of paths}, a path is a list of (row, col). One walk for all words."""
    trie = build_trie(words)
    found = {}
    for word in words:
        found[word] = []
    for row in range(len(matrix)):
        for col in range(len(matrix[0])):
            extend_path(matrix, row, col, trie, [], found)
    return found


def count_turns(path):
    """How many times the path changes direction. 0 is a straight line."""
    turns = 0
    for i in range(2, len(path)):
        row_before = path[i - 1][0] - path[i - 2][0]
        col_before = path[i - 1][1] - path[i - 2][1]
        row_now = path[i][0] - path[i - 1][0]
        col_now = path[i][1] - path[i - 1][1]
        if (row_before, col_before) != (row_now, col_now):
            turns += 1
    return turns


def search_words(matrix, words):
    """Same result shape as search.search_words, plus every path of the word."""
    found = find_paths(matrix, words)
    results = []
    for word in words:
        paths = sorted(found[word], key=count_turns)  # the simplest way first
        cells = []
        if len(paths) > 0:
            cells = paths[0]
        results.append({"word": word, "found": len(paths) > 0, "cells": cells,
                        "corrected": [], "paths": paths, "shown": 0})
    return results


def show_next_path(results):
    """Key n: show the next way of writing every word that has several.

    Returns a new list, so the overlay notices the change and draws again.
    """
    for result in results:
        if len(result["paths"]) > 1:
            result["shown"] = (result["shown"] + 1) % len(result["paths"])
            result["cells"] = result["paths"][result["shown"]]
    return list(results)
