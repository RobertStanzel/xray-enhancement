# How it works

The pipeline runs four steps in order: denoise, contrast (CLAHE), sharpen and
gamma. The order matters - denoising goes first because CLAHE amplifies whatever
is in the image, so if the noise is still there it gets amplified too.

## 1. Denoise (`denoise.py`)

Two options, both from OpenCV:

- **Median filter** - replaces each pixel with the median of its neighbourhood.
  Good at removing speckle / salt-and-pepper noise while keeping edges sharp,
  because the median ignores outliers.
- **Bilateral filter** - a blur that is also weighted by intensity difference,
  so it smooths flat areas but keeps edges. Gentler but slower.

## 2. Contrast (`contrast.py`)

This is the part written by hand with NumPy.

### Global histogram equalization (baseline)

1. Build the intensity histogram.
2. Take the cumulative sum (the CDF).
3. Scale the CDF to `[0, 255]` - that's the lookup table.
4. Map every pixel through the table.

Using the CDF as the mapping flattens the output histogram, which is what
"equalization" means. The problem is it uses **one** mapping for the whole
image, so on an X-ray it overdoes the contrast and makes the background noise
loud. It's only kept as a baseline to compare against.

### CLAHE (the main algorithm)

CLAHE = Contrast Limited Adaptive Histogram Equalization. It fixes the two
problems above:

- **Adaptive / local** - the image is split into an N×N grid of tiles and each
  tile gets its own equalization, so local detail shows up.
- **Contrast limited** - before building each tile's mapping, its histogram is
  *clipped*: no bin is allowed to go above a limit, and the clipped pixels are
  spread back evenly over all bins. Capping the bin height caps the slope of the
  CDF, which caps how much the contrast (and the noise) can be boosted.

If each tile just used its own mapping you'd get visible blocky seams between
tiles. To avoid that, every pixel's output is a **bilinear blend** of the
mappings of the four nearest tile centres. Near the borders there's no neighbour
to blend with, so it just falls back to the nearest tile.

The implementation is checked against `cv2.createCLAHE` in the tests - not for
being identical (the rounding and redistribution differ), just for being close.

## 3. Sharpen (`sharpen.py`)

**Unsharp masking:**

```
sharp = original + amount * (original - blur)
```

`original - blur` is the high-frequency detail (the edges). Adding a multiple of
it back makes the edges stronger without inventing new structure. It's done in
float so the values don't wrap around, then clipped back to `[0, 255]`.

**Gamma** is an optional brightness tweak, `out = 255 * (in/255) ** gamma`, done
with a 256-entry lookup table. Below 1 it brightens the dark areas, above 1 it
darkens them, and 1 does nothing.

## 4. Metrics (`metrics.py`)

There's no clean "ground truth" X-ray to compare against, so PSNR/SSIM don't
apply. Instead we measure a few properties directly and compare them before vs
after:

- **Entropy** - spread of the histogram, in bits. Higher = more detail.
- **Contrast** - standard deviation of the pixel values.
- **Sharpness** - mean gradient magnitude. Higher = sharper edges.
- **Noise** - std of the Laplacian response, a rough proxy for noise level.

Read them as trends, not exact scores: after enhancement entropy, contrast and
sharpness usually go up, and denoising brings the noise estimate down.
