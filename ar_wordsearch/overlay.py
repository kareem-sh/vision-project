"""Task F: draw the solution on the video, as if it were on the paper."""
import cv2 as cv
import numpy as np

from . import grid, tracking

# one color per word (BGR)
COLORS = [(60, 70, 235), (230, 130, 40), (80, 180, 40), (20, 160, 245), (180, 70, 150),
          (140, 170, 20), (150, 70, 235), (40, 120, 150), (200, 200, 60), (90, 90, 200)]
SMOOTH = 0.5      # part of the previous corners kept, against shaking
FAST_MOVE = 20    # pixels: above this do not smooth, the lines would lag
BAR_HEIGHT = 70


def make_canvas(rows, cols, results):
    """The lines of the found words on a black image as big as the flat grid."""
    canvas = np.zeros((rows * grid.CELL, cols * grid.CELL, 3), np.uint8)
    for i in range(len(results)):
        if not results[i]["found"]:
            continue
        first_row, first_col = results[i]["cells"][0]
        last_row, last_col = results[i]["cells"][-1]
        start = (first_col * grid.CELL + grid.CELL // 2, first_row * grid.CELL + grid.CELL // 2)
        end = (last_col * grid.CELL + grid.CELL // 2, last_row * grid.CELL + grid.CELL // 2)
        # a thick line in OpenCV already has round ends
        cv.line(canvas, start, end, COLORS[i % len(COLORS)], grid.CELL // 2, cv.LINE_AA)
    return canvas


class Overlay:
    def __init__(self):
        self.canvas = None
        self.results = None  # the results the canvas was drawn for
        self.corners = None  # smoothed corners

    def smooth(self, corners):
        if self.corners is None or np.abs(corners - self.corners).max() > FAST_MOVE:
            self.corners = corners.copy()
        else:
            self.corners = SMOOTH * self.corners + (1 - SMOOTH) * corners
        return self.corners.astype(np.float32)

    def draw(self, image, tracker):
        """Blend the word lines into the BGR image (changes the image)."""
        if not tracker.visible():
            self.corners = None
            return image
        rows = tracker.grid.rows
        cols = tracker.grid.cols
        if self.results is not tracker.results:  # redraw only for new results
            self.canvas = make_canvas(rows, cols, tracker.results)
            self.results = tracker.results

        canvas = self.canvas.copy()
        # no lines over cells that a hand or a pen covers
        for row in range(rows):
            for col in range(cols):
                if tracker.covered[row, col]:
                    top = row * grid.CELL
                    left = col * grid.CELL
                    canvas[top:top + grid.CELL, left:left + grid.CELL] = 0

        corners = self.smooth(tracker.grid.corners)
        # work only on the rectangle around the grid: much faster than the frame
        x, y, w, h = cv.boundingRect(corners)
        left = max(x, 0)
        top = max(y, 0)
        right = min(x + w, image.shape[1])
        bottom = min(y + h, image.shape[0])
        if right <= left or bottom <= top:  # the grid is outside the picture
            return image
        inside = corners - np.array([left, top], np.float32)
        H_inv = cv.getPerspectiveTransform(tracking.flat_corners(rows, cols), inside)
        layer = cv.warpPerspective(canvas, H_inv, (right - left, bottom - top))

        region = image[top:bottom, left:right]  # a view: writing it changes image
        mask = cv.cvtColor(layer, cv.COLOR_BGR2GRAY)  # not zero where a line is
        blended = cv.addWeighted(region, 0.45, layer, 0.55, 0)
        cv.copyTo(blended, mask, region)  # much faster than NumPy mask indexing
        return image


def add_status_bar(image, tracker, fps):
    """A bar under the video: the words, the state and the FPS."""
    bar = np.zeros((BAR_HEIGHT, image.shape[1], 3), np.uint8)
    bar[:] = (60, 40, 30)
    found = 0
    x = 10
    for i in range(len(tracker.words)):
        color = (130, 130, 130)  # not found (or not read yet)
        if i < len(tracker.results) and tracker.results[i]["found"]:
            color = COLORS[i % len(COLORS)]
            found += 1
        text = tracker.words[i]
        (width, height), base = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv.rectangle(bar, (x, 8), (x + width + 12, 34), color, -1)
        cv.putText(bar, text, (x + 6, 27), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        x += width + 20
    info = f"found {found}/{len(tracker.words)}   state {tracker.state}   FPS {fps:.1f}"
    cv.putText(bar, info, (10, 58), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return np.vstack([image, bar])
