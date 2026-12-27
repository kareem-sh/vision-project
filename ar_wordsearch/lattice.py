"""Task B fallback: a grid without an outline, found from the letters themselves."""
import cv2 as cv
import numpy as np

from . import video

WIDTH = 1280        # letters are searched on a copy at most this wide
MIN_LETTERS = 48    # fewer linked letters are not a grid
MIN_FILLED = 0.85   # part of the lattice places that must hold a letter
MAX_BLOBS = 800     # a sheet has a few hundred; more is clutter, and slow to compare


def letter_centers(binary):
    """Centers and sizes of the blobs that could be letters."""
    count, labels, stats, centers = cv.connectedComponentsWithStats(binary)
    x, y, w, h, area = stats[1:].T  # 0 is the background
    size = np.maximum(w, h)
    fits = (size >= 8) & (size <= min(binary.shape) // 10) & (area >= 15)
    boxes = np.stack([x + w / 2, y + h / 2], axis=1)
    return boxes[fits], size[fits]


def lonely(points, sizes):
    """Grid letters stand apart; the letters of a written word almost touch."""
    if len(points) < MIN_LETTERS or len(points) > MAX_BLOBS:
        return points[:0], 0.0
    gaps = np.linalg.norm(points[:, None] - points[None], axis=2)
    np.fill_diagonal(gaps, np.inf)
    nearest = gaps.min(axis=1)
    apart = nearest > 1.3 * sizes
    if apart.sum() < MIN_LETTERS:
        return points[:0], 0.0
    return points[apart], float(np.median(nearest[apart]))


def link(points, pitch):
    """(row, col) of every letter in the biggest group of regular neighbours."""
    offsets = points[None] - points[:, None]  # offsets[i, j] goes from i to j
    lengths = np.linalg.norm(offsets, axis=2)
    near = (lengths > 0.7 * pitch) & (lengths < 1.35 * pitch)
    angles = np.arctan2(offsets[..., 1], offsets[..., 0])
    # the rows may be turned: four times the angle is the same for all 4 directions
    tilt = np.angle(np.exp(4j * angles[near]).sum()) / 4
    quarter = (angles - tilt) / (np.pi / 2)
    direction = np.round(quarter).astype(int) % 4  # right, down, left, up
    near &= np.abs(quarter - np.round(quarter)) < 0.22  # no diagonal neighbours
    steps = [(0, 1), (1, 0), (0, -1), (-1, 0)]

    best = {}
    seen = set()
    for first in range(len(points)):
        if first in seen:
            continue
        place = {first: (0, 0)}
        queue = [first]
        for i in queue:  # the list grows while we walk it
            for j in np.flatnonzero(near[i]):
                if int(j) not in place:
                    row, col = steps[direction[i, j]]
                    place[int(j)] = (place[i][0] + row, place[i][1] + col)
                    queue.append(int(j))
        seen.update(place)
        if len(place) > len(best):
            best = place
    return best


def find_corners(gray):
    """The 4 corners half a cell around the outer letters, or None."""
    scale = min(1.0, WIDTH / gray.shape[1])
    small = cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    points, sizes = letter_centers(video.binarize_adaptive(small))
    points, pitch = lonely(points, sizes)
    if len(points) == 0:
        return None
    place = link(points, pitch)
    if len(place) < MIN_LETTERS:
        return None

    cells = np.array(list(place.values()))  # (row, col)
    cells -= cells.min(axis=0)
    rows, cols = cells.max(axis=0) + 1
    if not (8 <= rows <= 16 and 8 <= cols <= 16):
        return None
    if len(set(map(tuple, cells))) < MIN_FILLED * rows * cols:
        return None

    flat = cells[:, ::-1].astype(np.float32)  # as (x, y)
    H, inliers = cv.findHomography(flat, points[list(place)].astype(np.float32),
                                   cv.RANSAC, 0.2 * pitch)
    if H is None:
        return None
    outer = np.array([[-0.5, -0.5], [cols - 0.5, -0.5],
                      [cols - 0.5, rows - 0.5], [-0.5, rows - 0.5]], np.float32)
    corners = cv.perspectiveTransform(outer.reshape(-1, 1, 2), H).reshape(4, 2) / scale
    height, width = gray.shape
    if (corners < -2).any() or (corners > [width + 2, height + 2]).any():
        return None  # part of the sheet is outside the picture
    return corners.astype(np.float32)
