"""
stlite entrypoint — the Sign Language classifier running fully in the browser.

Mirrors the local ``app.py`` UI, but uses the dependency-light ``src.webmodel``
(pure NumPy) with weights loaded from ``model.npz``, so no scikit-learn is
needed inside the browser (Pyodide) runtime.
"""
import os

import pandas as pd
import streamlit as st
from PIL import Image

from src import config, image_utils, webmodel

MODEL_NPZ = "model.npz"
SAMPLES_DIR = "samples"

st.set_page_config(
    page_title="Sign Language Classifier",
    page_icon="🤟",
    layout="centered",
)


@st.cache_resource
def _params():
    return webmodel.load_params(MODEL_NPZ)


def _confidence_chart(probabilities: dict, top_n: int = 5) -> pd.DataFrame:
    series = (
        pd.Series(probabilities, name="probability")
        .sort_values(ascending=False)
        .head(top_n)
    )
    return series.rename_axis("letter").reset_index()


def _show_prediction(pixels) -> None:
    pred = webmodel.predict(pixels, _params())
    st.markdown(f"## Prediction: **`{pred.letter}`**")
    st.metric("Confidence", f"{pred.confidence * 100:.1f}%")
    st.caption("Top-5 class probabilities")
    st.bar_chart(
        _confidence_chart(pred.probabilities),
        x="letter",
        y="probability",
        horizontal=True,
    )


def render_gallery() -> None:
    st.subheader("1 · Test with a dataset sample")
    st.write(
        "Pick a letter from the hold-out test set. These are the 28×28 "
        "grayscale hand images the model was trained on."
    )
    samples = sorted(f for f in os.listdir(SAMPLES_DIR) if f.endswith(".png"))
    if not samples:
        st.warning("No sample images found.")
        return

    letters = [os.path.splitext(f)[0] for f in samples]
    choice = st.selectbox("Letter", letters, index=0)
    img = Image.open(os.path.join(SAMPLES_DIR, f"{choice}.png"))

    col1, col2 = st.columns([1, 1.4])
    with col1:
        st.image(img, caption=f"True label: {choice}", width=180)
    with col2:
        _show_prediction(image_utils.preprocess_image(img, autocontrast=False))


def render_upload() -> None:
    st.subheader("2 · Test with your own image")
    st.info(
        "The model was trained on tightly-cropped 28×28 grayscale hands. "
        "Uploads are auto-converted to that format, but real-world photos "
        "differ from the training distribution, so accuracy on arbitrary "
        "pictures is expected to be lower.",
        icon="ℹ️",
    )
    uploaded = st.file_uploader("Upload a hand-sign image", type=["png", "jpg", "jpeg", "bmp"])
    if uploaded is None:
        return

    img = Image.open(uploaded)
    pixels = image_utils.preprocess_image(img, autocontrast=True)

    col1, col2, col3 = st.columns([1, 1, 1.4])
    with col1:
        st.image(img, caption="Uploaded", width=160)
    with col2:
        st.image(image_utils.array_to_image(pixels), caption="Preprocessed 28×28", width=160)
    with col3:
        _show_prediction(pixels)


def main() -> None:
    st.title("🤟 Sign Language MNIST Classifier")
    st.caption(
        "Runs entirely in your browser via stlite (WebAssembly) · "
        f"{len(config.LABELS)} ASL letters · hold-out test Macro-F1 ≈ 0.80"
    )

    tab_gallery, tab_upload = st.tabs(["📁 Dataset sample", "⬆️ Upload image"])
    with tab_gallery:
        render_gallery()
    with tab_upload:
        render_upload()

    with st.expander("About this model & its honest performance"):
        st.markdown(
            """
- **Classes:** 24 static ASL letters (J and Z excluded — they require motion).
- **Pipeline:** `StandardScaler → PCA(35) → MLPClassifier(128)`, exported to NumPy weights.
- **Honest metric:** the reported **Macro-F1 ≈ 0.80** comes from the independent
  hold-out **test set**, not cross-validation (which is inflated to ~1.0 by
  augmented near-duplicates — see `ANALYSIS.md`).
- **Common confusions:** morphologically similar signs (K↔U, T↔X, M↔N).
            """
        )


if __name__ == "__main__":
    main()
