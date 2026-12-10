"""The full pipeline: denoise -> CLAHE -> sharpen -> gamma.

enhance() returns every stage, not just the final image, so we can show them
side by side (original | denoised | global HE | CLAHE | final).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import contrast, denoise, sharpen


@dataclass
class PipelineParams:
    """All the pipeline settings, with defaults that work well on X-rays."""
    denoise_method: str = "median"   # "median", "bilateral" or "none"
    denoise_ksize: int = 3
    clip_limit: float = 3.0
    tiles: int = 8                   # tile grid is (tiles, tiles)
    sharpen_amount: float = 1.0
    sharpen_sigma: float = 1.0
    gamma: float = 1.0               # 1.0 = skip gamma


def enhance(img: np.ndarray, params: PipelineParams | None = None) -> dict[str, np.ndarray]:
    """Run the pipeline and return each stage in a dict.

    The order matters:
        1. denoise first so CLAHE doesn't amplify the noise
        2. CLAHE (the main contrast step)
        3. unsharp mask to bring back edges CLAHE softened
        4. gamma to fix the overall brightness (optional)

    "global_he" is only there for comparison - it's not part of the result.
    """
    params = params or PipelineParams()

    denoised = denoise.denoise(img, method=params.denoise_method, ksize=params.denoise_ksize)

    # Plain global HE, just to compare against (it's too aggressive on X-rays).
    global_he = contrast.equalize_hist_manual(denoised)

    # Main step.
    clahe = contrast.clahe_manual(
        denoised,
        tile_grid=(params.tiles, params.tiles),
        clip_limit=params.clip_limit,
    )
    sharpened = sharpen.unsharp_mask(clahe, amount=params.sharpen_amount, sigma=params.sharpen_sigma)
    final = sharpen.gamma_correct(sharpened, gamma=params.gamma)

    return {
        "original": img,
        "denoised": denoised,
        "global_he": global_he,
        "clahe": clahe,
        "final": final,
    }
