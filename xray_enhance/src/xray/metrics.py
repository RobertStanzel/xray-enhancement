"""Image quality metrics.

We don't have a clean "ground truth" X-ray to compare against, so PSNR/SSIM
aren't usable here. Instead we measure a few properties directly - information,
contrast, sharpness and noise - and compare them before vs after enhancement.
"""
from __future__ import annotations

import numpy as np


def entropy(img: np.ndarray, nbins: int = 256) -> float:
    """Shannon entropy of the histogram, in bits.

    Higher entropy means the intensities use more levels, i.e. more detail.
    Equalization and CLAHE usually raise it.
    """
    hist = np.bincount(img.ravel(), minlength=nbins).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]  # 0 * log2(0) := 0
    return float(-np.sum(p * np.log2(p)))


def contrast(img: np.ndarray) -> float:
    """Contrast = standard deviation of the pixel values.

    A low-contrast image has a small std; stretching the histogram raises it.
    """
    return float(img.std())


def sharpness(img: np.ndarray) -> float:
    """Sharpness = mean gradient magnitude.

    Sharp edges have big gradients, so this goes up when detail is enhanced and
    down when the image is blurred.
    """
    f = img.astype(np.float64)
    gx = np.gradient(f, axis=1)
    gy = np.gradient(f, axis=0)
    return float(np.mean(np.sqrt(gx ** 2 + gy ** 2)))


def noise_estimate(img: np.ndarray) -> float:
    """Rough noise estimate: std of the Laplacian response.

    The Laplacian picks up fine pixel-to-pixel changes, which in flat areas is
    mostly noise. So its std is a simple proxy for the noise level, and
    denoising should bring it down.
    """
    f = img.astype(np.float64)
    # 3x3 Laplacian using array shifts (no OpenCV here).
    lap = (
        -4 * f
        + np.roll(f, 1, axis=0)
        + np.roll(f, -1, axis=0)
        + np.roll(f, 1, axis=1)
        + np.roll(f, -1, axis=1)
    )
    # Drop the 1-pixel border where np.roll wraps around.
    return float(lap[1:-1, 1:-1].std())


def all_metrics(img: np.ndarray) -> dict[str, float]:
    """Return all the metrics as a rounded dict."""
    return {
        "entropy": round(entropy(img), 4),
        "contrast": round(contrast(img), 4),
        "sharpness": round(sharpness(img), 4),
        "noise": round(noise_estimate(img), 4),
    }
