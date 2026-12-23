import cv2 as cv
import numpy as np
import pytest

from ar_wordsearch import video as pp
from ar_wordsearch.video import VideoSource


def test_image_folder_is_read_in_order(tmp_path):
    for name, value in (("b.png", 200), ("a.png", 100)):
        cv.imwrite(str(tmp_path / name), np.full((4, 4, 3), value, np.uint8))
    video = VideoSource(tmp_path, hold=2)
    values = []
    while True:
        frame = video.read()
        if frame is None:
            break
        values.append(int(frame[0, 0, 0]))
    assert values == [100, 100, 200, 200]


def test_missing_source_raises():
    with pytest.raises(IOError):
        VideoSource("does_not_exist.mp4")


def test_psnr_of_identical_images_is_infinite():
    image = np.full((10, 10), 7, np.uint8)
    assert pp.psnr(image, image) == float("inf")


def test_psnr_of_known_error():
    clean = np.zeros((10, 10), np.uint8)
    assert pp.psnr(clean, clean + 255) == pytest.approx(0.0)


def test_adaptive_keeps_ink_under_shadow():
    image = np.tile(np.linspace(250, 60, 300), (100, 1))
    image[45:55, 20:30] *= 0.2    # ink on the bright side
    image[45:55, 270:280] *= 0.2  # ink on the dark side
    binary = pp.binarize_adaptive(image.astype(np.uint8))
    assert binary[50, 22] == 255 and binary[50, 272] == 255
    assert binary[10, 280] == 0   # shadowed paper is not ink


def test_motion_kernel_shape_and_sum():
    for length in [5, 9, 15]:
        kernel = pp.motion_blur_kernel(length, 30)
        assert kernel.shape == (length, length)
        assert kernel.min() >= 0
        assert kernel.sum() == pytest.approx(1.0, abs=1e-5)


def test_motion_kernel_horizontal_and_vertical():
    assert pp.motion_blur_kernel(9, 0)[4].sum() == pytest.approx(1.0, abs=1e-3)
    assert pp.motion_blur_kernel(9, 90)[:, 4].sum() == pytest.approx(1.0, abs=1e-3)
