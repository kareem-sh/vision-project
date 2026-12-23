"""Task A: video input, timing and preprocessing."""
import statistics
import sys
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


class VideoSource:
    """read() returns the next BGR frame, or None when the source is finished."""

    def __init__(self, source, width=1280, height=720, hold=30):
        self._capture = None
        self._images = []
        self._hold = hold  # frames each still image is repeated (simulates a video)
        self._count = 0
        source = str(source)
        path = Path(source)

        if source.isdigit():
            backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
            self._capture = cv2.VideoCapture(int(source), backend)
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        elif path.is_dir():
            self._images = sorted(p for p in path.iterdir()
                                  if p.suffix.lower() in IMAGE_EXTENSIONS)
        elif path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file():
            self._images = [path]
        else:
            self._capture = cv2.VideoCapture(source)

        opened = bool(self._images) if self._capture is None else self._capture.isOpened()
        if not opened:
            raise IOError(f"cannot open video source: {source}")

    def read(self):
        if self._capture is not None:
            ok, frame = self._capture.read()
            return frame if ok else None
        index = self._count // self._hold
        if index >= len(self._images):
            return None
        self._count += 1
        return cv2.imread(str(self._images[index]))

    def release(self):
        if self._capture is not None:
            self._capture.release()


class Timer:
    """Median time per stage and median FPS over the last `window` frames."""

    def __init__(self, window=60):
        self._window = window
        self._stages = {}
        self._frames = deque(maxlen=window)
        self._last_tick = None

    @contextmanager
    def stage(self, name):
        start = time.perf_counter()
        yield
        samples = self._stages.setdefault(name, deque(maxlen=self._window))
        samples.append((time.perf_counter() - start) * 1000.0)

    def tick(self):
        """Call once per frame."""
        now = time.perf_counter()
        if self._last_tick is not None:
            self._frames.append(now - self._last_tick)
        self._last_tick = now

    def pause(self):
        """Forget the last tick so paused time does not count as a slow frame."""
        self._last_tick = None

    def fps(self):
        return 1.0 / statistics.median(self._frames) if self._frames else 0.0

    def stage_ms(self):
        return {name: statistics.median(s) for name, s in self._stages.items()}


# ---- preprocessing ----

FILTERS = ("none", "gaussian", "median", "bilateral")


def to_gray(image):
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def denoise(gray, method="gaussian"):
    if method == "none":
        return gray
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (5, 5), 0)
    if method == "median":
        return cv2.medianBlur(gray, 5)
    if method == "bilateral":
        return cv2.bilateralFilter(gray, 7, 50, 50)
    raise ValueError(f"unknown filter: {method}")


def binarize_otsu(gray):
    """One global threshold for the whole image. Ink becomes white (255)."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def binarize_adaptive(gray, block_size=31, c=10):
    """A threshold per pixel from its neighbourhood. Ink becomes white (255)."""
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, block_size, c)


def psnr(clean, degraded):
    """Peak signal to noise ratio in dB. Higher means closer to the clean image."""
    mse = np.mean((clean.astype(np.float64) - degraded.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(255.0 ** 2 / mse))


def motion_blur_kernel(length, angle_deg):
    """Kernel that imitates a camera moving `length` pixels in direction `angle_deg`.

    Returns a float32 square array with an odd side (length, or length + 1),
    all values >= 0 and summing to 1. angle 0 = horizontal, 90 = vertical.
    """
    # TODO(student): 5-8 lines. See tests/test_video.py for what is checked.
    raise NotImplementedError


def add_motion_blur(image, length=9, angle_deg=0.0):
    return cv2.filter2D(image, -1, motion_blur_kernel(length, angle_deg))
