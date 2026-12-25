"""Task E: read the sheet once, then only follow it from frame to frame.

States: SEARCH -> LOCK -> READ -> TRACK -> LOST -> SEARCH
"""
import cv2 as cv
import numpy as np

from . import grid, letters, search, video

STILL = 10           # pixels: corners that move less than this are "still"
LOCK_FRAMES = 3      # still detections in a row before reading
READ_FRAMES = 5      # readings that vote for every letter
HOLD_FRAMES = 10     # frames the lines stay on screen after the sheet is lost
MIN_POINTS = 12      # fewer tracked points than this means lost
REFILL_POINTS = 60   # pick new points when fewer than this remain
CHECK_EVERY = 30     # frames between two full detections while tracking
LOOK_EVERY = 3       # frames between two looks for covered cells
SAME_CELL = 0.75     # correlation above this: the cell looks as it did
MARGIN = 16          # only the middle of the old cell is searched for
NEW_SHEET = 0.6      # part of the cells that must change to call it another sheet


def flat_corners(rows, cols):
    width = cols * grid.CELL
    height = rows * grid.CELL
    return np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)


def project(points, H):
    """Move an array of (x, y) points with a homography."""
    moved = cv.perspectiveTransform(points.reshape(-1, 1, 2).astype(np.float32), H)
    return moved.reshape(-1, 2)


def align_corners(corners, target):
    """Turn the order of the corners until they match the target order best."""
    best = corners
    best_distance = None
    for turns in range(4):
        turned = np.roll(corners, -turns, axis=0)
        distance = np.linalg.norm(turned - target, axis=1).max()
        if best_distance is None or distance < best_distance:
            best = turned
            best_distance = distance
    return best, best_distance


def changed_cells(reference, current, rows, cols):
    """True for every cell that no longer looks like it did when it was read."""
    changed = np.zeros((rows, cols), bool)
    for row in range(rows):
        for col in range(cols):
            top = row * grid.CELL
            left = col * grid.CELL
            now = current[top:top + grid.CELL, left:left + grid.CELL]
            # the middle of the old cell may be a few pixels away in the new one
            before = reference[top + MARGIN:top + grid.CELL - MARGIN,
                               left + MARGIN:left + grid.CELL - MARGIN]
            if now.std() < 10:  # no letter visible at all
                changed[row, col] = True
                continue
            score = cv.matchTemplate(now, before, cv.TM_CCOEFF_NORMED).max()
            changed[row, col] = score < SAME_CELL
    return changed


def second_item(pair):
    return pair[1]


def vote(reads):
    """One matrix out of several readings: the most frequent letter of every cell."""
    rows = len(reads[0][0])
    cols = len(reads[0][0][0])
    matrix = []
    confidence = []
    candidates = []
    for row in range(rows):
        matrix.append([])
        confidence.append([])
        candidates.append([])
        for col in range(cols):
            votes = {}
            totals = {}  # letter -> sum of its scores over the readings
            for read_matrix, read_confidence, read_candidates in reads:
                letter = read_matrix[row][col]
                votes[letter] = votes.get(letter, 0) + 1
                for name, score in read_candidates[row][col]:
                    totals[name] = totals.get(name, 0.0) + score
            winner = max(votes, key=votes.get)
            mean = totals.get(winner, 0.0) / len(reads)
            others = []
            for name in totals:
                if name != winner:
                    others.append((name, totals[name] / len(reads)))
            others.sort(key=second_item, reverse=True)
            matrix[row].append(winner)
            confidence[row].append(mean)
            candidates[row].append([(winner, mean)] + others[:2])
    return matrix, confidence, candidates


class Tracker:
    def __init__(self, words):
        self.words = words
        self.reset()

    def reset(self):
        self.state = "SEARCH"
        self.grid = None         # pose of the sheet in the current frame
        self.results = []        # from search.search_words
        self.letters = []
        self.covered = None      # rows x cols of True/False
        self.reference = None    # flat image of the sheet when it was read
        self.reads = []
        self.still = 0
        self.lost = 0
        self.changes = 0
        self.frames = 0
        self.detections = 0      # how many frames needed a full detection
        self.gray = None         # previous frame, for optical flow
        self.points = None       # tracked points in the previous frame
        self.flat_points = None  # where each of them is on the flat grid
        self.best_sharpness = 0.0

    def visible(self):
        """True while the solution should be drawn."""
        if self.grid is None or len(self.results) == 0:
            return False
        if self.state == "TRACK":
            return True
        return self.state == "LOST" and self.lost <= HOLD_FRAMES

    def update(self, frame):
        """Process one frame."""
        gray = video.to_gray(frame)
        self.frames += 1
        if self.state == "SEARCH":
            self.search_sheet(gray)
        elif self.state == "LOCK":
            self.lock(gray)
        elif self.state == "LOST":
            self.recover(gray)
        elif not self.follow(gray):  # READ and TRACK need the new pose
            self.state = "LOST"
            self.lost = 0
        elif self.state == "READ":
            self.read(gray)
        else:
            self.check(gray)
        self.gray = gray

    def detect(self, gray):
        self.detections += 1
        return grid.detect_grid(gray)

    def flat_view(self, gray):
        """The current frame warped with the current pose."""
        size = (self.grid.cols * grid.CELL, self.grid.rows * grid.CELL)
        return cv.warpPerspective(gray, self.grid.H, size)

    # ---- finding the sheet ----

    def search_sheet(self, gray):
        found = self.detect(gray)
        if found is None:
            return
        if self.resume(gray, found):
            return
        self.grid = found
        self.results = []
        self.still = 1
        self.state = "LOCK"

    def resume(self, gray, found):
        """If this is the sheet we already read, continue without reading again."""
        if self.reference is None:
            return False
        rows = self.reference.shape[0] // grid.CELL
        cols = self.reference.shape[1] // grid.CELL
        best = None
        best_changed = None
        for turns in range(4):  # the corners may start somewhere else now
            turned = grid.rotate_grid(found, gray, turns)
            if (turned.rows, turned.cols) != (rows, cols):
                continue
            changed = changed_cells(self.reference, turned.warped, rows, cols)
            if best is None or changed.mean() < best_changed.mean():
                best = turned
                best_changed = changed
        if best is None or best_changed.mean() >= NEW_SHEET:
            return False
        self.grid = best
        self.covered = best_changed
        self.changes = 0
        self.start_points(gray)
        self.state = "TRACK"
        return True

    def lock(self, gray):
        found = self.detect(gray)
        if found is None:
            self.state = "SEARCH"
            return
        corners, distance = align_corners(found.corners, self.grid.corners)
        same_size = sorted([found.rows, found.cols]) == sorted([self.grid.rows, self.grid.cols])
        if same_size and distance < STILL:
            self.still += 1
        else:
            self.still = 1
        self.grid = found
        if self.still >= LOCK_FRAMES:
            self.reads = []
            self.best_sharpness = 0.0
            self.start_points(gray)
            self.state = "READ"

    def recover(self, gray):
        self.lost += 1
        found = self.detect(gray)
        if found is not None:
            if self.resume(gray, found):
                return
            self.grid = found
            self.results = []
            self.still = 1
            self.state = "LOCK"
        elif self.lost > HOLD_FRAMES:
            self.state = "SEARCH"

    # ---- following the sheet ----

    def start_points(self, gray):
        """Choose corner points inside the grid and remember their flat position."""
        mask = np.zeros(gray.shape, np.uint8)
        cv.fillConvexPoly(mask, self.grid.corners.astype(np.int32), 255)
        points = cv.goodFeaturesToTrack(gray, maxCorners=150, qualityLevel=0.01,
                                        minDistance=8, mask=mask)
        if points is None:
            self.points = np.zeros((0, 2), np.float32)
            self.flat_points = self.points
            return
        self.points = points.reshape(-1, 2)
        self.flat_points = project(self.points, self.grid.H)

    def follow(self, gray):
        """Update the pose with Lucas-Kanade optical flow. False when lost."""
        if len(self.points) < MIN_POINTS or gray.shape != self.gray.shape:
            return False
        old = self.points.reshape(-1, 1, 2)
        new, status, error = cv.calcOpticalFlowPyrLK(self.gray, gray, old, None)
        # track back again: a good point returns to where it started
        back, back_status, error = cv.calcOpticalFlowPyrLK(gray, self.gray, new, None)
        returned = np.linalg.norm((back - old).reshape(-1, 2), axis=1) < 1
        good = (status.ravel() == 1) & (back_status.ravel() == 1) & returned
        new = new.reshape(-1, 2)[good]
        flat = self.flat_points[good]
        if len(new) < MIN_POINTS:
            return False

        # RANSAC ignores points that moved differently, for example on a hand
        H_inv, inliers = cv.findHomography(flat, new, cv.RANSAC, 3)
        if H_inv is None or inliers.sum() < MIN_POINTS:
            return False
        rows = self.grid.rows
        cols = self.grid.cols
        corners = project(flat_corners(rows, cols), H_inv)
        if not cv.isContourConvex(corners) or cv.contourArea(corners) < 1000:
            return False

        self.grid = grid.Grid(corners, np.linalg.inv(H_inv), rows, cols, None)
        keep = inliers.ravel() == 1
        self.points = new[keep]
        self.flat_points = flat[keep]
        if len(self.points) < REFILL_POINTS:
            self.start_points(gray)
        return True

    # ---- reading and checking ----

    def read(self, gray):
        view = self.flat_view(gray)
        # do not read a blurred frame
        sharpness = cv.Laplacian(view, cv.CV_64F).var()
        self.best_sharpness = max(self.best_sharpness, sharpness)
        if sharpness < 0.5 * self.best_sharpness:
            return

        if len(self.reads) == 0:  # first reading: also decide which way is up
            self.grid.warped = view
            turned, matrix, confidence, candidates = search.find_orientation(
                self.grid, gray, self.words)
            self.grid = turned
            self.start_points(gray)
        else:
            self.grid.warped = view
            matrix, confidence, candidates = letters.read_grid(self.grid)
        self.reads.append((matrix, confidence, candidates))

        if len(self.reads) >= READ_FRAMES:
            matrix, confidence, candidates = vote(self.reads)
            self.letters = matrix
            self.results = search.search_words(matrix, candidates, self.words)
            self.reference = self.flat_view(gray)
            self.covered = np.zeros((self.grid.rows, self.grid.cols), bool)
            self.changes = 0
            self.state = "TRACK"

    def check(self, gray):
        """Now and then: covered cells, a replaced sheet, and drift of the pose."""
        if self.frames % LOOK_EVERY == 0:
            self.covered = changed_cells(self.reference, self.flat_view(gray),
                                         self.grid.rows, self.grid.cols)
            if self.covered.mean() >= NEW_SHEET:
                self.changes += 1
            else:
                self.changes = 0
            if self.changes >= 3:
                self.state = "SEARCH"  # search_sheet decides if it is a new one
                return

        if self.frames % CHECK_EVERY == 0:
            found = self.detect(gray)
            if found is None:
                return
            corners, distance = align_corners(found.corners, self.grid.corners)
            if distance < 2 * STILL:
                rows = self.grid.rows
                cols = self.grid.cols
                H = cv.getPerspectiveTransform(corners, flat_corners(rows, cols))
                self.grid = grid.Grid(corners, H, rows, cols, None)
                self.start_points(gray)
