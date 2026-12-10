"""Streamlit demo for the X-ray enhancement pipeline.

Run from the folder with this file in it:

    .venv/Scripts/streamlit run app.py

The sidebar has a slider for every pipeline setting. Changing one re-runs the
pipeline and redraws the five stages (original | denoised | global HE | CLAHE |
final) plus a before/after table of the metrics.
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

# Import from src without installing the package (same as the tests).
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from xray import io_utils, metrics, pipeline  # noqa: E402

DATA_DIR = Path(__file__).parent / "data" / "input"
OUTPUT_DIR = Path(__file__).parent / "data" / "output"

# Nicer captions for the stage keys that pipeline.enhance returns.
STAGE_LABELS = {
    "original": "Original",
    "denoised": "Denoised",
    "global_he": "Global HE (baseline)",
    "clahe": "CLAHE",
    "final": "Final (sharpen + gamma)",
}

# Default for every slider, matched to a widget by key below. The Reset button
# writes these back into session state. Keep in sync with PipelineParams.
PARAM_DEFAULTS = {
    "denoise_method": "median",
    "denoise_ksize": 3,
    "clip_limit": 3.0,
    "tiles": 8,
    "sharpen_amount": 1.0,
    "sharpen_sigma": 1.0,
    "gamma": 1.0,
}


st.set_page_config(page_title="X-ray Enhancement", layout="wide")


def load_source() -> tuple[np.ndarray | None, str]:
    """Return (grayscale image, name) from the chosen source, or (None, '')."""
    source = st.sidebar.radio("Image source", ["Sample dataset", "Upload"], index=0)

    if source == "Sample dataset":
        samples = io_utils.list_images(DATA_DIR) if DATA_DIR.exists() else []
        if not samples:
            st.sidebar.warning(
                f"No sample images in {DATA_DIR}. Run data/fetch_dataset.py first."
            )
            return None, ""
        choice = st.sidebar.selectbox("Sample", samples, format_func=lambda p: p.name)
        return io_utils.load_gray(choice), choice.name

    upload = st.sidebar.file_uploader(
        "Upload an X-ray", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
    )
    if upload is None:
        return None, ""
    raw = np.frombuffer(upload.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if img is None:
        st.sidebar.error("Could not decode that file as an image.")
        return None, ""
    return img, upload.name


def _reset_params() -> None:
    """Reset button: put the defaults back into session state.

    This runs before the sliders are rebuilt, which is why the reset actually
    sticks (setting them as widget value= args doesn't work once the user has
    moved the slider).
    """
    for key, value in PARAM_DEFAULTS.items():
        st.session_state[key] = value


def sidebar_params() -> pipeline.PipelineParams:
    """Build a ``PipelineParams`` from the sidebar controls."""
    st.sidebar.header("Pipeline parameters")

    # Seed defaults on first load; the widgets below read these from state.
    for key, value in PARAM_DEFAULTS.items():
        st.session_state.setdefault(key, value)

    st.sidebar.button(
        "Reset to defaults", use_container_width=True, on_click=_reset_params
    )

    st.sidebar.subheader("1. Denoise")
    denoise_method = st.sidebar.selectbox(
        "Method", ["median", "bilateral", "none"], key="denoise_method",
        help="How to remove sensor grain before enhancing. "
             "median: kills speckle, keeps edges sharp. "
             "bilateral: gentler, edge-preserving. none: skip denoising.",
    )
    denoise_ksize = st.sidebar.slider(
        "Median kernel size (odd)", 1, 15, step=2,
        disabled=denoise_method != "median", key="denoise_ksize",
        help="Neighbourhood size for the median filter. "
             "Larger = smoother, but loses fine detail.",
    )

    st.sidebar.subheader("2. CLAHE")
    clip_limit = st.sidebar.slider(
        "Clip limit", 1.0, 40.0, step=0.5, key="clip_limit",
        help="Strength of the local contrast boost. "
             "Low (~1) = almost no change; high = strong contrast but more noise.",
    )
    tiles = st.sidebar.slider(
        "Tile grid (NxN)", 1, 16, key="tiles",
        help="The image is split into an N×N grid and each tile is equalized "
             "locally. More tiles = more local detail; fewer = smoother/global.",
    )

    st.sidebar.subheader("3. Sharpen")
    sharpen_amount = st.sidebar.slider(
        "Amount", 0.0, 3.0, step=0.1, key="sharpen_amount",
        help="Edge-sharpening strength (unsharp mask). 0 = off.",
    )
    sharpen_sigma = st.sidebar.slider(
        "Sigma (blur radius)", 0.1, 5.0, step=0.1, key="sharpen_sigma",
        help="Scale of edges to sharpen. Small = fine detail; large = broad structures.",
    )

    st.sidebar.subheader("4. Gamma")
    gamma = st.sidebar.slider(
        "Gamma (1.0 = off)", 0.3, 3.0, step=0.05, key="gamma",
        help="Overall brightness rebalance. Below 1 brightens dark areas "
             "(lifts dark lung fields); above 1 darkens them. 1 = off.",
    )

    return pipeline.PipelineParams(
        denoise_method=denoise_method,
        denoise_ksize=denoise_ksize,
        clip_limit=clip_limit,
        tiles=tiles,
        sharpen_amount=sharpen_amount,
        sharpen_sigma=sharpen_sigma,
        gamma=gamma,
    )


def metrics_table(original: np.ndarray, final: np.ndarray) -> None:
    """Show a before/after table of the metrics, with the change for each."""
    before = metrics.all_metrics(original)
    after = metrics.all_metrics(final)
    rows = []
    for key in before:
        delta = after[key] - before[key]
        rows.append(
            {
                "metric": key,
                "before": before[key],
                "after": after[key],
                "change": f"{delta:+.4f}",
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)
    st.caption(
        "Higher entropy/contrast/sharpness usually means more visible detail, "
        "and lower noise means the denoise step worked. Read them as trends, "
        "not exact scores."
    )


def main() -> None:
    st.title("Medical X-ray Enhancement")
    st.write(
        "Denoise → **manual CLAHE** → unsharp mask → gamma. "
        "Adjust the parameters in the sidebar and compare every stage."
    )

    img, name = load_source()
    if img is None:
        st.info("Pick a sample or upload an X-ray from the sidebar to begin.")
        return

    params = sidebar_params()
    stages = pipeline.enhance(img, params)

    st.subheader(f"Processing stages — {name}")
    cols = st.columns(len(stages))
    for col, key in zip(cols, STAGE_LABELS):
        col.image(
            stages[key],
            caption=STAGE_LABELS[key],
            clamp=True,
            channels="GRAY",
            use_container_width=True,
        )

    st.subheader("Quality metrics (original vs final)")
    metrics_table(stages["original"], stages["final"])

    # Save options: download via the browser, or save straight into the project.
    stem = Path(name).stem or "xray"
    out_name = f"{stem}_enhanced.png"
    col_dl, col_save = st.columns(2)

    ok, buf = cv2.imencode(".png", stages["final"])
    if ok:
        col_dl.download_button(
            "Download enhanced image (PNG)",
            data=io.BytesIO(buf.tobytes()),
            file_name=out_name,
            mime="image/png",
            use_container_width=True,
        )

    # Save to data/output/ inside the project (save_gray makes the folder).
    if col_save.button("Save to data/output/", use_container_width=True):
        out_path = OUTPUT_DIR / out_name
        io_utils.save_gray(out_path, stages["final"])
        st.success(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
