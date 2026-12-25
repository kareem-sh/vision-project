"""Task C experiments: accuracy, confusion matrix, errors.

Run: python -m experiments.evaluate_letters
"""
import csv
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from ar_wordsearch import grid, letters, video

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def degrade(cell, kind, rng):
    """Make a clean cell harder to read."""
    if kind == "blur":
        return video.gaussian_blur(cell, 7)
    if kind == "motion":
        return video.add_motion_blur(cell, 7, 30)
    if kind == "noise":
        noisy = cell + rng.normal(0, 30, cell.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    if kind == "small":  # the letter as seen from far away
        small = cv.resize(cell, (20, 20), interpolation=cv.INTER_AREA)
        return cv.resize(small, (64, 64), interpolation=cv.INTER_LINEAR)
    if kind == "tiny":
        small = cv.resize(cell, (14, 14), interpolation=cv.INTER_AREA)
        return cv.resize(small, (64, 64), interpolation=cv.INTER_LINEAR)
    if kind == "rotate" or kind == "rotate12":
        angle = 6
        if kind == "rotate12":
            angle = 12
        turn = cv.getRotationMatrix2D((32, 32), angle, 1)
        return cv.warpAffine(cell, turn, (64, 64), borderValue=255)
    return cell


def test_cells():
    """(true letter, gray cell, condition): example sheets and held out fonts."""
    cells = []
    for name in ["example_1.png", "example_2.jpg"]:
        found = grid.detect_grid(cv.imread(str(ROOT / "data/examples" / name)))
        truth_file = ROOT / "data/ground_truth" / (name.split(".")[0] + ".txt")
        truth = truth_file.read_text().split()
        for row in range(found.rows):
            for col in range(found.cols):
                cells.append((truth[row][col], found.cell_image(row, col), "example"))

    rng = np.random.default_rng(0)
    for path in sorted((ROOT / "data/test_fonts").glob("*.png")):
        strip = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
        for kind in ["clean", "blur", "motion", "noise", "small", "tiny", "rotate", "rotate12"]:
            for i, letter in enumerate(letters.LETTERS):
                cell = strip[:, i * 64:(i + 1) * 64]
                cells.append((letter, degrade(cell, kind, rng), kind))
    return cells


def evaluate(cells):
    confusion = np.zeros((26, 26), int)
    errors = []
    correct = {}
    total = {}
    in_top3 = 0
    start = time.perf_counter()
    for truth, cell, condition in cells:
        best = letters.read_cell(cell)
        guess = best[0][0]
        total[condition] = total.get(condition, 0) + 1
        correct[condition] = correct.get(condition, 0) + int(guess == truth)
        rounded = []
        for letter, score in best:
            rounded.append((letter, round(score, 3)))
            if letter == truth:
                in_top3 += 1
        if guess != truth:
            errors.append((condition, truth, guess, rounded))
        if guess != "?":
            confusion[letters.LETTERS.index(truth), letters.LETTERS.index(guess)] += 1
    ms = (time.perf_counter() - start) * 1000 / len(cells)

    accuracy = {}
    for name in total:
        accuracy[name] = round(correct[name] / total[name], 4)
    accuracy["all"] = round(sum(correct.values()) / len(cells), 4)
    accuracy["top3"] = round(in_top3 / len(cells), 4)
    return accuracy, confusion, errors, ms


def save_confusion(confusion, path):
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["true\\read"] + list(letters.LETTERS))
        for i, letter in enumerate(letters.LETTERS):
            writer.writerow([letter] + confusion[i].tolist())


def main():
    cells = test_cells()
    accuracy, confusion, errors, ms = evaluate(cells)
    print(f"errors={len(errors)} of {len(cells)}  {ms:.2f}ms/cell {accuracy}")
    summary = {"cells": len(cells), "errors": len(errors), "accuracy": accuracy}
    (RESULTS / "letters.json").write_text(json.dumps(summary, indent=2))
    save_confusion(confusion, RESULTS / "confusion_matrix.csv")
    with open(RESULTS / "letter_errors.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["condition", "true", "read", "top3"])
        writer.writerows(errors)
    pairs = []
    for i in range(26):
        for j in range(26):
            if i != j and confusion[i, j] > 0:
                pairs.append((int(confusion[i, j]), letters.LETTERS[i] + "->" + letters.LETTERS[j]))
    print("most confused:", sorted(pairs, reverse=True)[:10])


if __name__ == "__main__":
    main()
