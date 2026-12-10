"""Small helpers for loading and saving grayscale X-ray images."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# File extensions we accept as input images.
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_gray(path: str | Path) -> np.ndarray:
    """Load an image as a 2D uint8 grayscale array.

    X-rays are grayscale anyway, and keeping everything 2D makes the rest of
    the code simpler.
    """
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def save_gray(path: str | Path, img: np.ndarray) -> None:
    """Save a 2D uint8 array to disk, creating parent folders as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def list_images(folder: str | Path) -> list[Path]:
    """Return a sorted list of image files in ``folder``."""
    folder = Path(folder)
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
