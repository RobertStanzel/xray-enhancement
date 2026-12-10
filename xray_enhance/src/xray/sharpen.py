"""Sharpening (unsharp masking) and optional gamma correction."""
from __future__ import annotations

import cv2
import numpy as np


def unsharp_mask(
    img: np.ndarray,
    amount: float = 1.0,
    sigma: float = 1.0,
) -> np.ndarray:
    """Sharpen using unsharp masking.

    sharp = original + amount * (original - blur)

    (original - blur) is the edge detail; adding it back boosts the edges.
    amount is the strength (0 = no change), sigma is the blur radius. Work in
    float so uint8 doesn't wrap around, then clip back to [0, 255].
    """
    f = img.astype(np.float32)
    blur = cv2.GaussianBlur(f, ksize=(0, 0), sigmaX=sigma)
    sharp = f + amount * (f - blur)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def gamma_correct(img: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Gamma correction using a lookup table.

    out = 255 * (in / 255) ** gamma

    gamma < 1 brightens the dark areas, gamma > 1 darkens them, gamma = 1 does
    nothing. Using a 256-entry LUT is faster than doing the power per pixel.
    """
    if abs(gamma - 1.0) < 1e-6:
        return img.copy()
    x = np.arange(256, dtype=np.float32) / 255.0
    lut = np.clip(np.round((x ** gamma) * 255.0), 0, 255).astype(np.uint8)
    return lut[img]
