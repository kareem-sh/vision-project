"""T1 measurements: filters (PSNR, time) and Otsu vs adaptive under uneven light.

Run:  python -m experiments.compare_preprocessing
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch import video as pp

CLEAN = "data/examples/example_1.png"
OUTPUT = Path("results/preprocessing.json")


def degradations(clean, rng):
    gaussian = np.clip(clean + rng.normal(0, 20, clean.shape), 0, 255).astype(np.uint8)
    salt_pepper = clean.copy()
    noise = rng.random(clean.shape)
    salt_pepper[noise < 0.02] = 0
    salt_pepper[noise > 0.98] = 255
    images = {"gaussian_noise": gaussian, "salt_pepper": salt_pepper}
    try:
        images["motion_blur"] = pp.add_motion_blur(clean, 15, 20)
    except NotImplementedError:
        print("motion_blur_kernel is not written yet, skipping motion blur")
    return images


def median_ms(function, repeats=15):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append((time.perf_counter() - start) * 1000)
    return float(np.median(samples))


def ink_f1(truth, result):
    """1.0 means the two binary images mark exactly the same ink pixels."""
    truth, result = truth > 0, result > 0
    both = np.logical_and(truth, result).sum()
    return float(2 * both / max(truth.sum() + result.sum(), 1))


def main():
    clean = cv2.imread(CLEAN, cv2.IMREAD_GRAYSCALE)
    rng = np.random.default_rng(0)

    filters = []
    for name, degraded in degradations(clean, rng).items():
        for method in pp.FILTERS:
            filters.append({
                "degradation": name,
                "filter": method,
                "psnr_db": round(pp.psnr(clean, pp.denoise(degraded, method)), 2),
                "ms": round(median_ms(lambda: pp.denoise(degraded, method)), 2),
            })

    light = np.linspace(1.0, 0.25, clean.shape[1])  # bright left, shadowed right
    shadowed = (clean * light).astype(np.uint8)
    truth = pp.binarize_otsu(clean)
    thresholds = {
        "otsu": round(ink_f1(truth, pp.binarize_otsu(shadowed)), 3),
        "adaptive": round(ink_f1(truth, pp.binarize_adaptive(shadowed)), 3),
    }

    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps({"filters": filters, "threshold_ink_f1": thresholds},
                                 indent=2))
    for row in filters:
        print(f"{row['degradation']:15s} {row['filter']:10s} "
              f"{row['psnr_db']:6.2f} dB {row['ms']:7.2f} ms")
    print("uneven light, ink F1:", thresholds)


if __name__ == "__main__":
    main()
