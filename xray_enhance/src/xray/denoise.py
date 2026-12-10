"""Denoising step.

Done first in the pipeline, because CLAHE amplifies whatever is in the image.
If we don't remove the noise first, CLAHE amplifies that too.
"""
from __future__ import annotations

import cv2
import numpy as np


def denoise(
    img: np.ndarray,
    method: str = "median",
    ksize: int = 3,
    bilateral_d: int = 7,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0,
) -> np.ndarray:
    """Denoise a 2D uint8 image.

    method is "median", "bilateral" or "none". ksize is the median window size
    (must be odd). The bilateral_* args are only used for the bilateral filter.

    Median removes speckle/salt-and-pepper noise and keeps edges sharp.
    Bilateral is a blur that keeps edges too, but it's slower.
    """
    if method == "none":
        return img.copy()
    if method == "median":
        if ksize % 2 == 0:
            ksize += 1  # OpenCV requires an odd kernel size
        return cv2.medianBlur(img, ksize)
    if method == "bilateral":
        return cv2.bilateralFilter(img, bilateral_d, sigma_color, sigma_space)
    raise ValueError(f"Unknown denoise method: {method!r}")
