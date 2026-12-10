# X-ray Enhancement

An image-processing project that enhances medical X-rays. The pipeline denoises
the image, boosts local contrast with a hand-written CLAHE, sharpens the edges
and optionally adjusts the brightness. There's a small Streamlit app to try it
out interactively and see every stage side by side.

The contrast step (global histogram equalization and CLAHE) is implemented from
scratch with NumPy - no `cv2.equalizeHist`, `cv2.createCLAHE` or skimage. That's
the part the project is really about; see [`docs/EXPLANATION.md`](docs/EXPLANATION.md).

## Layout

```
.
├── requirements.txt
├── docs/EXPLANATION.md        # how the algorithms work
└── xray_enhance/
    ├── app.py                 # Streamlit app
    ├── Launch X-ray Enhancer.bat   # double-click launcher (Windows)
    ├── src/xray/              # the package
    │   ├── io_utils.py        # load/save grayscale images
    │   ├── denoise.py         # median / bilateral denoising
    │   ├── contrast.py        # global HE + CLAHE (by hand, NumPy only)
    │   ├── sharpen.py         # unsharp mask + gamma
    │   ├── metrics.py         # entropy / contrast / sharpness / noise
    │   └── pipeline.py        # the full denoise -> CLAHE -> sharpen -> gamma chain
    ├── tests/                 # pytest tests for the contrast code
    └── data/                  # dataset + fetch script (see data/README.md)
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (use source .venv/bin/activate on Linux/Mac)
pip install -r requirements.txt
```

> Prefer a fixed version? Grab the source zip from the
> [Releases page](https://github.com/RobertStanzel/xray-enhancement/releases).

## Run the app

From the `xray_enhance` folder:

```bash
streamlit run app.py
```

On Windows you can also just double-click `xray_enhance/Launch X-ray Enhancer.bat`.

The app opens in the browser. Pick a sample image (or upload your own), move the
sliders, and compare the stages: original, denoised, global HE (baseline), CLAHE
and the final result. A table shows the quality metrics before and after.

You can download the enhanced image, or save it straight into the project with
the "Save to data/output/" button (it goes to `xray_enhance/data/output/`).

## Tests

```bash
pytest xray_enhance/tests
```

## Dataset

Three freely-licensed chest X-rays from Wikimedia Commons, with sources and
licenses listed in [`xray_enhance/data/README.md`](xray_enhance/data/README.md).
You can re-download them with `python xray_enhance/data/fetch_dataset.py`.
