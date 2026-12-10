"""Contrast enhancement: histogram equalization and CLAHE.

Both of these are written by hand with NumPy - no cv2.equalizeHist,
cv2.createCLAHE or skimage. This is the part we had to implement ourselves.

equalize_hist_manual is plain global HE. It uses one mapping for the whole
image, which on X-rays blows up the contrast and the background noise. That's
why it's only kept as a baseline to compare against.

clahe_manual does it per tile instead (so local detail shows up) and clips each
tile's histogram so the contrast - and the noise - can't blow up as much.
"""
from __future__ import annotations

import numpy as np


def equalize_hist_manual(img: np.ndarray, nbins: int = 256) -> np.ndarray:
    """Global histogram equalization (baseline).

    Steps:
        1. histogram with np.bincount
        2. cumulative sum (the CDF)
        3. scale the CDF to [0, 255] -> this is the lookup table
        4. map every pixel through the LUT

    Using the CDF as the mapping is what flattens the output histogram, which
    is what equalization means.
    """
    if img.dtype != np.uint8:
        raise ValueError("equalize_hist_manual expects a uint8 image")

    hist = np.bincount(img.ravel(), minlength=nbins)
    cdf = np.cumsum(hist)

    # Subtract the smallest non-zero CDF value so the darkest pixel that's
    # actually there maps to 0 (otherwise a bright image never hits black).
    nonzero = cdf[cdf > 0]
    cdf_min = nonzero[0]
    denom = img.size - cdf_min
    if denom <= 0:
        # Only one intensity in the image, nothing to equalize.
        return img.copy()

    lut = np.round((cdf - cdf_min) / denom * (nbins - 1))
    lut = np.clip(lut, 0, nbins - 1).astype(np.uint8)
    return lut[img]


def _tile_lut(tile: np.ndarray, clip_limit: float, nbins: int) -> np.ndarray:
    """Build one tile's LUT: histogram -> clip -> redistribute -> CDF.

    clip_limit is a multiple of the flat bin height (tile_pixels / nbins), same
    as OpenCV does it. clip_limit=1 clips at the mean so the histogram is almost
    flat (barely any change); bigger values allow more contrast.
    """
    tile_pixels = tile.size
    hist = np.bincount(tile.ravel(), minlength=nbins).astype(np.float64)

    # Clip the histogram and spread the clipped part back over all the bins.
    # Capping the bin height caps the slope of the CDF, so the contrast (and the
    # noise) can't blow up the way it does with plain equalization.
    limit = max(clip_limit * tile_pixels / nbins, 1.0)
    excess = np.sum(np.maximum(hist - limit, 0.0))
    hist = np.minimum(hist, limit)
    hist += excess / nbins  # spread the clipped pixels evenly

    # CDF -> LUT. Clipping + redistributing keeps the pixel count the same, so
    # we just divide by tile_pixels.
    cdf = np.cumsum(hist)
    lut = np.round(cdf / tile_pixels * (nbins - 1))
    return np.clip(lut, 0, nbins - 1).astype(np.uint8)


def clahe_manual(
    img: np.ndarray,
    tile_grid: tuple[int, int] = (8, 8),
    clip_limit: float = 3.0,
    nbins: int = 256,
) -> np.ndarray:
    """CLAHE, done by hand. This is the main algorithm of the project.

    tile_grid is how many tiles to split the image into (rows, cols), clip_limit
    is the clip height as a multiple of the flat bin height (like OpenCV), and
    nbins is the number of histogram bins (256 for 8-bit).

    Steps:
      a. pad the image so it divides evenly into tiles, crop it back at the end
      b. histogram of each tile
      c. clip each histogram and redistribute the excess
      d. turn each one into a per-tile LUT (its CDF)
      e. for each pixel, blend (bilinear) between the 4 nearest tile LUTs. This
         gets rid of the blocky seams you'd get from using one LUT per tile, and
         at the borders it just falls back to the nearest tile.
    """
    if img.dtype != np.uint8:
        raise ValueError("clahe_manual expects a uint8 image")
    if img.ndim != 2:
        raise ValueError("clahe_manual expects a 2D grayscale image")

    gy, gx = tile_grid
    h, w = img.shape

    # (a) Pad so the size divides evenly into tiles. Tile size is ceil(h/gy).
    # Reflect-pad (mirror) instead of a black border so the padded pixels don't
    # throw off the edge tiles' histograms.
    th = -(-h // gy)  # ceil(h / gy)
    tw = -(-w // gx)  # ceil(w / gx)
    pad_b, pad_r = th * gy - h, tw * gx - w
    padded = np.pad(img, ((0, pad_b), (0, pad_r)), mode="reflect")

    # (b)-(d) One LUT per tile, kept in a (gy, gx, nbins) table.
    lut_table = np.empty((gy, gx, nbins), dtype=np.uint8)
    for i in range(gy):
        for j in range(gx):
            tile = padded[i * th:(i + 1) * th, j * tw:(j + 1) * tw]
            lut_table[i, j] = _tile_lut(tile, clip_limit, nbins)

    # (e) Bilinear blend between the 4 nearest tile centres. A tile centre is at
    # (i + 0.5) tiles down and across, so dividing the pixel coordinate by the
    # tile size and subtracting 0.5 gives a fractional tile index: the integer
    # part picks the tiles, the fractional part is the blend weight.
    ph, pw = padded.shape
    ty = np.arange(ph) / th - 0.5          # fractional tile row per pixel row
    tx = np.arange(pw) / tw - 0.5          # fractional tile col per pixel col

    i0 = np.floor(ty).astype(int)
    j0 = np.floor(tx).astype(int)
    fy = ty - i0                            # vertical weight in [0, 1)
    fx = tx - j0                            # horizontal weight in [0, 1)
    i1, j1 = i0 + 1, j0 + 1

    # Clamp the indices. Near the borders i0 and i1 end up the same tile, so the
    # blend just uses that one tile's LUT.
    i0 = np.clip(i0, 0, gy - 1)
    i1 = np.clip(i1, 0, gy - 1)
    j0 = np.clip(j0, 0, gx - 1)
    j1 = np.clip(j1, 0, gx - 1)

    # Broadcast the row/col indices and weights to full 2D grids.
    I0 = i0[:, None]; I1 = i1[:, None]
    J0 = j0[None, :]; J1 = j1[None, :]
    wy = fy[:, None]; wx = fx[None, :]
    v = padded  # pixel value indexes the last axis of the LUT table

    # Look each pixel up in its 4 surrounding tile LUTs, then blend.
    top_left = lut_table[I0, J0, v].astype(np.float64)
    top_right = lut_table[I0, J1, v].astype(np.float64)
    bot_left = lut_table[I1, J0, v].astype(np.float64)
    bot_right = lut_table[I1, J1, v].astype(np.float64)

    top = top_left * (1 - wx) + top_right * wx
    bot = bot_left * (1 - wx) + bot_right * wx
    out = top * (1 - wy) + bot * wy

    out = np.clip(np.round(out), 0, nbins - 1).astype(np.uint8)
    return out[:h, :w]  # crop away the reflect padding
