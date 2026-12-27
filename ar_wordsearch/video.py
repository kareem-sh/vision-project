"""Task A: video input, timing and preprocessing."""
import statistics
import sys
import time
from collections import deque
from pathlib import Path

import cv2 as cv
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def open_capture(source):
    """Open a camera index or a video file."""
    if not source.isdigit():
        return cv.VideoCapture(source)
    # DirectShow opens webcams much faster on Windows
    if sys.platform == "win32":
        backend = cv.CAP_DSHOW
    else:
        backend = cv.CAP_ANY
    capture = cv.VideoCapture(int(source), backend)
    capture.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
    # compressed frames: many USB webcams are slow at 720p without this
    capture.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv.CAP_PROP_FPS, 30)
    width = capture.get(cv.CAP_PROP_FRAME_WIDTH)
    height = capture.get(cv.CAP_PROP_FRAME_HEIGHT)
    code = int(capture.get(cv.CAP_PROP_FOURCC))  # four characters packed in a number
    name = ""
    for i in range(4):
        name += chr((code >> (8 * i)) & 255)
    fps = capture.get(cv.CAP_PROP_FPS)
    print(f"camera: {width:.0f}x{height:.0f} at {fps:.0f} FPS, format {name}")
    return capture


def read_image(path, flags=cv.IMREAD_COLOR):
    """Like cv.imread, but it also works when the path has Arabic letters."""
    try:
        data = np.fromfile(str(path), np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv.imdecode(data, flags)


class VideoSource:
    """Frames from a camera index, a video file, an image or a folder of images."""

    def __init__(self, source, hold=1500):
        source = str(source)
        path = Path(source)
        self.capture = None
        self.images = []
        self.path = None   # the still image that was decoded last
        self.image = None

        files = []
        if path.is_dir():
            for file in sorted(path.iterdir()):
                if file.suffix.lower() in IMAGE_EXTENSIONS:
                    files.append(file)
        elif path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file():
            files = [path]
        else:
            self.capture = open_capture(source)
        # each still image is repeated `hold` times, so it behaves like a video
        for file in files:
            for i in range(hold):
                self.images.append(file)

        has_images = len(self.images) > 0
        has_video = self.capture is not None and self.capture.isOpened()
        if not has_images and not has_video:
            raise IOError(f"cannot open video source: {source}")

    def read(self):
        """Next BGR frame, or None when the source is finished."""
        if self.capture is not None:  # camera or video file
            ok, frame = self.capture.read()
            if ok:
                return frame
            return None

        while len(self.images) > 0:
            path = self.images.pop(0)  # take the first path out of the list
            if path != self.path:  # decode a still image once, not on every frame
                self.path = path
                self.image = read_image(path)
            if self.image is not None:  # a file that cannot be decoded is skipped
                return self.image.copy()  # the caller may draw on it
        return None

    def release(self):
        if self.capture is not None:
            self.capture.release()


class Timer:
    """Median duration of each stage over the last 60 frames."""

    def __init__(self):
        self.samples = {}  # stage name -> recent durations in ms

    def add(self, name, start):
        """Record the time passed since `start` (a time.perf_counter() value)."""
        elapsed = (time.perf_counter() - start) * 1000
        self.samples.setdefault(name, deque(maxlen=60)).append(elapsed)

    def ms(self, name):
        if name not in self.samples:
            return 0.0
        return statistics.median(self.samples[name])

    def fps(self):
        frame_ms = self.ms("frame")
        if frame_ms == 0:
            return 0.0
        return 1000 / frame_ms

    def summary(self):
        parts = []
        for name in self.samples:
            parts.append(f"{name} {self.ms(name):.1f}ms")
        return "  ".join(parts)


# ---- preprocessing ----

def to_gray(image):
    """Lab 6 helper: a gray image is returned as it is."""
    if image.ndim == 2:  # already one channel
        return image
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


def gaussian_blur(image, size=5):
    """Lab 2: weighted average, nearer neighbours count more."""
    return cv.GaussianBlur(image, (size, size), sigmaX=0)


def median_blur(image, size=5):
    """Lab 2: middle value of the neighbourhood, removes salt and pepper."""
    return cv.medianBlur(image, size)


def bilateral_blur(image):
    """Like Gaussian, but neighbours of a different brightness barely count."""
    return cv.bilateralFilter(image, 7, 50, 50)


def no_filter(image):
    return image


FILTERS = {
    "none": no_filter,
    "gaussian": gaussian_blur,
    "median": median_blur,
    "bilateral": bilateral_blur,
}


def denoise(gray, method="gaussian"):
    return FILTERS[method](gray)


def binarize_otsu(gray):
    """Lab 7: one threshold for the whole image. Ink becomes white."""
    flags = cv.THRESH_BINARY_INV + cv.THRESH_OTSU
    threshold, binary = cv.threshold(gray, 0, 255, flags)  # the 0 is ignored by Otsu
    return binary


def binarize_adaptive(gray, block_size=31, c=10):
    """Lab 7: a threshold per pixel from its neighbourhood. Ink becomes white."""
    return cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv.THRESH_BINARY_INV, block_size, c)


def is_light_on_dark(flat, tile=40):
    """True for a flat sheet with light letters on a dark background.

    Ink covers the smaller part of its surroundings. Every small tile votes on
    its own, so a shadow over half the sheet is not mistaken for a dark sheet.
    """
    votes = 0  # above zero: most tiles are mainly dark
    for top in range(0, flat.shape[0] - tile + 1, tile):
        for left in range(0, flat.shape[1] - tile + 1, tile):
            part = flat[top:top + tile, left:left + tile]
            if part.std() < 10:  # nothing printed here, so no vote
                continue
            dark = np.count_nonzero(binarize_otsu(part))
            votes += 1 if dark > part.size / 2 else -1
    return votes > 0


def psnr(clean, degraded):
    """Peak signal to noise ratio in dB. Higher means closer to the clean image."""
    mse = np.mean((clean.astype(float) - degraded.astype(float)) ** 2)
    if mse == 0:  # identical images
        return float("inf")
    return float(10 * np.log10(255 ** 2 / mse))


def motion_blur_kernel(length, angle_deg):
    """A line of `length` pixels: every output pixel becomes the average along it."""
    size = length
    if size % 2 == 0:
        size = size + 1  # odd, so the kernel has a center pixel
    center = size // 2
    kernel = np.zeros((size, size), np.float32)
    kernel[center, :] = 1  # horizontal line in the middle row
    rotation = cv.getRotationMatrix2D((center, center), angle_deg, 1)
    kernel = cv.warpAffine(kernel, rotation, (size, size))
    return kernel / kernel.sum()  # sum 1 keeps the brightness unchanged


def add_motion_blur(image, length=9, angle_deg=0):
    return cv.filter2D(image, -1, motion_blur_kernel(length, angle_deg))
