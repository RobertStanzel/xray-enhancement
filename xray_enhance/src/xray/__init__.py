"""X-ray enhancement package.

Modules:
    io_utils  - load/save grayscale images
    denoise   - median / bilateral denoising
    contrast  - histogram equalization and CLAHE (written by hand, NumPy only)
    sharpen   - unsharp masking and gamma
    metrics   - image quality metrics
    pipeline  - the full denoise -> CLAHE -> sharpen -> gamma chain
"""

__all__ = ["io_utils", "denoise", "contrast", "sharpen", "metrics", "pipeline"]
