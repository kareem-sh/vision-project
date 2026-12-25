import numpy as np

from ar_wordsearch import grid, overlay, tracking


def result(word, cells):
    return {"word": word, "found": len(cells) > 0, "cells": cells, "corrected": []}


def test_canvas_has_one_line_per_found_word():
    results = [result("AB", [(0, 0), (0, 1)]), result("NO", [])]
    canvas = overlay.make_canvas(4, 5, results)
    assert canvas.shape == (4 * grid.CELL, 5 * grid.CELL, 3)
    assert tuple(canvas[32, 64]) == overlay.COLORS[0]  # between the two cells
    assert canvas[200, 200].sum() == 0


def test_smoothing_follows_fast_moves_at_once():
    painter = overlay.Overlay()
    start = np.zeros((4, 2), np.float32)
    painter.smooth(start)
    assert np.allclose(painter.smooth(start + 4), start + 2)     # small: smoothed
    assert np.allclose(painter.smooth(start + 100), start + 100)  # big: immediate


def test_status_bar_adds_a_strip():
    tracker = tracking.Tracker(["AB", "CD"])
    out = overlay.add_status_bar(np.zeros((100, 300, 3), np.uint8), tracker, 20)
    assert out.shape == (100 + overlay.BAR_HEIGHT, 300, 3)


def test_nothing_drawn_before_reading():
    tracker = tracking.Tracker(["AB"])
    image = np.full((100, 100, 3), 7, np.uint8)
    assert (overlay.Overlay().draw(image, tracker) == 7).all()
