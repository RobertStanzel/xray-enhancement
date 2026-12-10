"""Tests for the contrast algorithms.

Our CLAHE is checked against cv2.createCLAHE, but only for being close (small
mean difference), not identical - the rounding and the way the clipped pixels
get redistributed differ, so the outputs won't match exactly.
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import pytest

# So we can import from src without installing the package.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from xray import contrast  # noqa: E402


@pytest.fixture
def sample() -> np.ndarray:
    """A fixed 256x256 uint8 test image (same every run)."""
    rng = np.random.default_rng(0)
    base = np.linspace(0, 255, 256, dtype=np.float64)
    img = np.tile(base, (256, 1))                     # horizontal gradient
    img += rng.normal(0, 20, size=(256, 256))         # some noise/texture
    return np.clip(img, 0, 255).astype(np.uint8)


def test_output_dtype_and_shape(sample):
    out = contrast.clahe_manual(sample, tile_grid=(8, 8), clip_limit=3.0)
    assert out.dtype == np.uint8
    assert out.shape == sample.shape


def test_constant_image_stays_constant():
    """A flat image has no detail, so CLAHE should leave it flat."""
    flat = np.full((100, 120), 127, dtype=np.uint8)
    out = contrast.clahe_manual(flat, tile_grid=(8, 8), clip_limit=3.0)
    assert np.all(out == out.flat[0]), "constant input should give a constant output"


def test_global_he_constant_stays_constant():
    flat = np.full((64, 64), 42, dtype=np.uint8)
    out = contrast.equalize_hist_manual(flat)
    assert np.all(out == 42)


def test_clip_limit_one_is_nearly_flat_mapping():
    """clip_limit=1 clips at the mean, so each tile's LUT is almost a straight
    ramp (almost no remapping). Checked two ways:
      1. on a full-range image a straight LUT is basically the identity, so the
         output stays close to the input.
      2. the tile LUT is closer to a straight ramp than it is with a big clip
         limit (which allows a steep, curved mapping).
    """
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(256, 256), dtype=np.uint8)  # fills [0, 255]

    out = contrast.clahe_manual(img, tile_grid=(8, 8), clip_limit=1.0)
    mad = np.mean(np.abs(out.astype(float) - img.astype(float)))
    assert mad < 4.0, f"clip_limit=1 should be ~identity on a full-range image, MAD={mad:.2f}"

    ramp = np.arange(256)
    lut_flat = contrast._tile_lut(img[:32, :32], clip_limit=1.0, nbins=256)
    lut_steep = contrast._tile_lut(img[:32, :32], clip_limit=40.0, nbins=256)
    dev_flat = np.mean(np.abs(lut_flat - ramp))
    dev_steep = np.mean(np.abs(lut_steep - ramp))
    assert dev_flat < dev_steep, "clip_limit=1 LUT should be closer to a linear ramp"


def test_non_uint8_rejected():
    with pytest.raises(ValueError):
        contrast.clahe_manual(np.zeros((10, 10), dtype=np.float32))


def test_matches_opencv_clahe(sample):
    """Should be close to cv2.createCLAHE (close, not identical)."""
    mine = contrast.clahe_manual(sample, tile_grid=(8, 8), clip_limit=3.0)
    cv = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(sample)
    mad = np.mean(np.abs(mine.astype(float) - cv.astype(float)))
    print(f"\nMean absolute difference vs cv2.createCLAHE: {mad:.3f}")
    assert mad < 12.0, f"too far from OpenCV CLAHE: MAD={mad:.2f}"


def test_global_he_increases_contrast():
    """Global HE should spread out a low-contrast image (bigger std)."""
    rng = np.random.default_rng(1)
    low = np.clip(rng.normal(128, 10, size=(128, 128)), 0, 255).astype(np.uint8)
    out = contrast.equalize_hist_manual(low)
    assert out.std() > low.std()
