"""A fake camera for the tests: an example page moved by known homographies."""
import cv2 as cv
import numpy as np

# inner edge of the grid frame on example_1.png
PAGE_CORNERS = np.array([[100, 250], [1140, 250], [1140, 1290], [100, 1290]], np.float32)


def camera_frame(page, angle=0, scale=0.38, shift=(0, 0), tilt=0.0):
    """The page seen in a 1280x720 frame. Returns (frame, true grid corners)."""
    height, width = page.shape[:2]
    center = np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1]])
    turn = np.eye(3)
    turn[:2] = cv.getRotationMatrix2D((0, 0), angle, scale)
    lean = np.array([[1, 0, 0], [0, 1, 0], [tilt, tilt / 2, 1]])
    place = np.array([[1, 0, 640 + shift[0]], [0, 1, 360 + shift[1]], [0, 0, 1]])
    M = place @ lean @ turn @ center
    frame = cv.warpPerspective(page, M, (1280, 720), borderValue=(110, 120, 130))
    corners = cv.perspectiveTransform(PAGE_CORNERS.reshape(-1, 1, 2), M).reshape(4, 2)
    return frame, corners
