"""Regression tests for problems found by the review."""
import cv2 as cv
import numpy as np

from ar_wordsearch import overlay, tracking, video
from ar_wordsearch.__main__ import load_words, save_snapshot
from tests.synthetic import camera_frame

PAGE = cv.imread("data/examples/example_1.png")
WORDS = open("words.txt").read().split()


def solved_tracker(image):
    tracker = tracking.Tracker(WORDS)
    for i in range(14):
        tracker.update(image)
    assert tracker.state == "TRACK"
    return tracker


def test_word_file_with_bom(tmp_path):
    path = tmp_path / "words.txt"
    path.write_text("camera\npixel\n", encoding="utf-8-sig")
    assert load_words(path) == ["CAMERA", "PIXEL"]


def test_no_lines_over_a_covered_cell():
    frame = camera_frame(PAGE)[0]
    tracker = solved_tracker(frame)
    row, col = tracker.results[0]["cells"][1]
    x, y = tracker.grid.cell_center(row, col)
    tracker.covered[row, col] = True
    output = overlay.Overlay().draw(frame.copy(), tracker)
    assert np.array_equal(output[int(y), int(x)], frame[int(y), int(x)])


def test_another_sheet_of_the_same_size_is_read_again():
    frame = camera_frame(PAGE)[0]
    tracker = solved_tracker(frame)
    other = cv.imread("data/sheets/wasla_10x10.png")
    other = cv.resize(other, None, fx=0.6, fy=0.6, interpolation=cv.INTER_AREA)
    picture = np.full((720, 1280, 3), 120, np.uint8)
    picture[20:20 + other.shape[0], 400:400 + other.shape[1]] = other[:700]
    for i in range(40):
        tracker.update(picture)
    found = 0
    for result in tracker.results:
        found += int(result["found"])
    assert found < 3  # the words of the first sheet are gone


def test_reading_does_not_wait_forever_after_a_sharp_first_frame():
    frame = camera_frame(PAGE)[0]
    tracker = tracking.Tracker(WORDS)
    while tracker.state != "READ":
        tracker.update(frame)
    tracker.update(frame)  # one sharp frame, then the picture stays soft
    soft = cv.GaussianBlur(frame, (5, 5), 0)
    for i in range(40):
        tracker.update(soft)
    assert tracker.state == "TRACK"


def test_corrected_word_is_marked_and_long_lists_wrap():
    tracker = tracking.Tracker(["ELEPHANT"] * 10)
    image = np.zeros((100, 640, 3), np.uint8)
    assert overlay.add_status_bar(image, tracker, 30).shape[0] > 100 + overlay.BAR_HEIGHT
    plain = overlay.add_status_bar(image, tracker, 30)
    tracker.results = [{"word": "ELEPHANT", "found": True, "cells": [], "corrected": [(0, 0)]}]
    assert not np.array_equal(plain, overlay.add_status_bar(image, tracker, 30))


def test_snapshot_keeps_a_clean_frame(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame = np.zeros((20, 20, 3), np.uint8)
    output = np.full((30, 20, 3), 200, np.uint8)
    save_snapshot(frame, output, tracking.Tracker(["AB"]))
    files = sorted((tmp_path / "snapshots").iterdir())
    assert len(files) == 3
    assert cv.imread(str(files[1])).max() == 0 or cv.imread(str(files[0])).max() == 0


def test_unreadable_picture_is_skipped(tmp_path):
    (tmp_path / "a.png").write_bytes(b"not a picture")
    cv.imwrite(str(tmp_path / "b.png"), np.zeros((8, 8, 3), np.uint8))
    source = video.VideoSource(tmp_path, hold=2)
    assert source.read() is not None


def test_picture_on_an_arabic_path(tmp_path):
    folder = tmp_path / "\u0635\u0648\u0631"
    folder.mkdir()
    ok, data = cv.imencode(".png", np.zeros((8, 8, 3), np.uint8))
    data.tofile(str(folder / "a.png"))
    assert video.VideoSource(folder, hold=1).read() is not None


def test_word_with_a_space(tmp_path):
    path = tmp_path / "words.txt"
    path.write_text("ice cream\n")
    assert load_words(path) == ["ICECREAM"]
