"""Task B: find the letter grid in a frame and flatten it."""
import cv2 as cv
import numpy as np

from . import lattice, video

CELL = 64             # side of one cell in the flattened grid
DETECT_WIDTH = 640    # contours are searched on a copy this wide
TEST_SIZE = 640       # side of the square used to count rows and columns
MIN_AREA = 0.005      # a grid covers at least this part of the frame
MIN_LINES = 8
MAX_LINES = 16


class Grid:
    def __init__(self, corners, H, rows, cols, warped, framed=True):
        self.framed = framed            # False: no printed outline to hold on to
        self.corners = corners          # 4 points in the frame, clockwise
        self.H = H                      # frame -> flat grid
        self.H_inv = np.linalg.inv(H)   # flat grid -> frame
        self.rows = rows
        self.cols = cols
        self.warped = warped            # flat gray image, rows*CELL x cols*CELL

    def cell_image(self, row, col):
        top = row * CELL
        left = col * CELL
        return self.warped[top:top + CELL, left:left + CELL]

    def cell_center(self, row, col):
        """Center of a cell, in frame pixels."""
        flat_point = np.array([(col + 0.5) * CELL, (row + 0.5) * CELL, 1.0])
        x, y, w = self.H_inv @ flat_point
        return (float(x / w), float(y / w))

    def neighbors(self, row, col):
        """The cells around (row, col): up to 8 of them."""
        result = []
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                r = row + dr
                c = col + dc
                is_itself = dr == 0 and dc == 0
                inside = 0 <= r < self.rows and 0 <= c < self.cols
                if inside and not is_itself:
                    result.append((r, c))
        return result


def find_candidates(gray, width=DETECT_WIDTH, min_area=None):
    """Convex four sided contours, smallest first, in full frame pixels.

    The search runs on a copy `width` pixels wide. min_area is in pixels of that
    copy; without it, MIN_AREA of the picture is used.
    """
    scale = min(1.0, width / gray.shape[1])
    small = cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    binary = video.binarize_adaptive(small)
    contours, hierarchy = cv.findContours(binary, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)

    if min_area is None:
        min_area = MIN_AREA * small.shape[0] * small.shape[1]
    # drop the small contours first: there can be thousands of them
    big = []
    for contour in contours:
        if cv.contourArea(contour) >= min_area:
            big.append(contour)

    candidates = []
    for contour in sorted(big, key=cv.contourArea):
        perimeter = cv.arcLength(contour, True)
        polygon = cv.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(polygon) == 4 and cv.isContourConvex(polygon):
            points = polygon.reshape(4, 2).astype(np.float32) / scale
            candidates.append(points)
    return candidates


def order_corners(points):
    """Clockwise on screen, starting with the corner nearest the top left."""
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]  # by angle = going around the shape
    first = np.argmin(ordered[:, 0] + ordered[:, 1])
    return np.roll(ordered, -first, axis=0)


def find_same_quad(gray, corners):
    """The same four corners found at full resolution, or None."""
    # search only around the grid, which is much faster than the whole frame
    x, y, w, h = cv.boundingRect(corners)
    left = max(x - 20, 0)
    top = max(y - 20, 0)
    crop = gray[top:y + h + 20, left:x + w + 20]

    smallest = 0.5 * cv.contourArea(corners)  # we know how big the frame is
    for candidate in find_candidates(crop, crop.shape[1], smallest):
        candidate = candidate + np.array([left, top], np.float32)
        matched = corners.copy()
        worst = 0
        for i in range(4):
            distances = np.linalg.norm(candidate - corners[i], axis=1)
            matched[i] = candidate[np.argmin(distances)]
            worst = max(worst, distances.min())
        if worst < 12:  # the same quadrilateral
            return matched
    return None


def sharpen_corners(gray, corners):
    """Move every corner to the exact pixel position, even between two pixels."""
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    return cv.cornerSubPix(gray, corners.copy(), (3, 3), (-1, -1), criteria)


def refine_corners(gray, corners):
    """The small copy gives rough corners: find them again at full resolution."""
    matched = find_same_quad(gray, corners)
    if matched is None:
        matched = corners
    return sharpen_corners(gray, matched)


def flatten(gray, corners, width, height):
    """Perspective warp of the four corners onto a width x height rectangle."""
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    H = cv.getPerspectiveTransform(corners, target)
    return cv.warpPerspective(gray, H, (width, height)), H


def rotate_grid(found, gray, turns):
    """The same grid seen turned by `turns` quarter turns (counter clockwise).

    Turning the order of the corners turns the flat picture, so cell_center
    and H_inv stay correct afterwards.
    """
    corners = np.roll(found.corners, -turns, axis=0)
    rows = found.rows
    cols = found.cols
    if turns % 2 == 1:
        rows, cols = cols, rows
    warped, H = flatten(gray, corners, cols * CELL, rows * CELL)
    return Grid(corners, H, rows, cols, warped, found.framed)


def count_lines(profile):
    """Number of evenly spaced letter lines in an ink profile, or 0 if not a grid."""
    size = len(profile)
    margin = size // 50  # ignore what is left of the frame at both ends
    has_ink = profile > 0.1 * profile[margin:size - margin].max()
    has_ink[:margin] = False
    has_ink[size - margin:] = False

    # each run of inked positions is one line of letters
    centers = []
    start = None
    for i in range(size):
        if has_ink[i] and start is None:
            start = i
        elif not has_ink[i] and start is not None:
            if i - start >= 4:  # shorter runs are noise
                centers.append((start + i) / 2)
            start = None

    if len(centers) < MIN_LINES or len(centers) > MAX_LINES:
        return 0
    gaps = np.diff(centers)
    spacing = np.median(gaps)
    if gaps.min() < 0.7 * spacing or gaps.max() > 1.3 * spacing:
        return 0
    # in a grid the first and last letters sit half a cell away from the frame
    for edge_distance in [centers[0], size - centers[-1]]:
        if abs(edge_distance - spacing / 2) > 0.3 * spacing:
            return 0
    return len(centers)


def remove_lines(ink):
    """Drop everything longer than the biggest cell: ruled lines are not letters."""
    longest = TEST_SIZE // MIN_LINES
    count, labels, stats, centers = cv.connectedComponentsWithStats(ink.astype(np.uint8))
    sides = stats[:, [cv.CC_STAT_WIDTH, cv.CC_STAT_HEIGHT]]
    length = sides.max(axis=1)
    keep = length <= longest
    keep[0] = False  # the background
    # a broken piece of a line: thin, and clearly longer than the letters
    if keep.any():
        thin = sides.min(axis=1) < 0.2 * length
        keep &= ~(thin & (length > 1.4 * np.median(length[keep])))
    return keep[labels]


def count_rows_cols(gray, corners):
    flat, H = flatten(gray, corners, TEST_SIZE, TEST_SIZE)
    ink = video.binarize_adaptive(video.denoise(flat, "median")) > 0
    ink = remove_lines(ink)
    rows = count_lines(ink.sum(axis=1))  # ink in every pixel row
    cols = count_lines(ink.sum(axis=0))  # ink in every pixel column
    return rows, cols


def detect_grid(frame, thorough=True, unframed=True):
    """The Grid in this frame, or None when there is no grid.

    The negative picture is searched second: there, white letters on a black
    sheet look like any printed sheet. Grid.warped is always the real picture.
    thorough=False looks only for a dark outline, which is much faster.
    unframed=False skips the search for a sheet that has no outline.
    """
    gray = video.to_gray(frame)
    pictures = [gray, 255 - gray] if thorough else [gray]
    for picture in pictures:
        for candidate in find_candidates(picture):
            corners = order_corners(candidate)
            rows, cols = count_rows_cols(picture, corners)
            if rows == 0 or cols == 0:
                continue  # for example the edge of the paper
            flat, H = flatten(picture, corners, TEST_SIZE, TEST_SIZE)
            if video.is_light_on_dark(flat):
                continue  # the negative picture gives its real outline
            corners = refine_corners(picture, corners)
            warped, H = flatten(gray, corners, cols * CELL, rows * CELL)
            return Grid(corners, H, rows, cols, warped)
    return detect_without_outline(gray) if thorough and unframed else None


def detect_without_outline(gray):
    """For sheets with no frame around the letters, or with no lines at all."""
    for picture in [gray, 255 - gray]:
        corners = lattice.find_corners(picture)
        if corners is None:
            continue
        corners = order_corners(corners)
        rows, cols = count_rows_cols(picture, corners)
        flat, H = flatten(picture, corners, TEST_SIZE, TEST_SIZE)
        if rows == 0 or cols == 0 or video.is_light_on_dark(flat):
            continue
        warped, H = flatten(gray, corners, cols * CELL, rows * CELL)
        return Grid(corners, H, rows, cols, warped, framed=False)
    return None
