"""
Interactive Streamlit demo for the Sign Language MNIST classifier.

Two ways to test the model:
  1. Gallery   -> pick a bundled dataset sample and see the prediction.
  2. Upload    -> upload your own image; it is grayscaled / resized to 28x28
                  and classified (with an honest note about distribution shift).

Run locally with:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src import config, image_utils, inference

SAMPLES_DIR = config.PROJECT_ROOT / "assets" / "samples"

st.set_page_config(
    page_title="Sign Language Classifier",
    page_icon="🤟",
    layout="centered",
)


@st.cache_resource
def _model():
    return inference.load_model(config.MODEL_FINAL_PATH)


def _confidence_chart(probabilities: dict, top_n: int = 5) -> pd.DataFrame:
    """Return the top-N (letter, probability) pairs as a tidy DataFrame."""
    series = (
        pd.Series(probabilities, name="probability")
        .sort_values(ascending=False)
        .head(top_n)
    )
    return series.rename_axis("letter").reset_index()


def _show_prediction(pixels: np.ndarray) -> None:
    """Run inference on a flat 784 pixel array and render the results."""
    package = _model()
    pred = inference.predict(pixels, package)

    st.markdown(f"## Prediction: **`{pred.letter}`**")
    st.metric("Confidence", f"{pred.confidence * 100:.1f}%")

    chart_df = _confidence_chart(pred.probabilities)
    st.caption("Top-5 class probabilities")
    st.bar_chart(chart_df, x="letter", y="probability", horizontal=True)


def render_gallery() -> None:
    st.subheader("1 · Test with a dataset sample")
    st.write(
        "Pick a letter from the hold-out test set. These are the 28×28 "
        "grayscale hand images the model was trained on."
    )
    samples = sorted(SAMPLES_DIR.glob("*.png"))
    if not samples:
        st.warning(
            "No sample images found. Run `python -m scripts.generate_samples` "
            "(requires the dataset in `input/`)."
        )
        return

    letters = [p.stem for p in samples]
    choice = st.selectbox("Letter", letters, index=0)
    sample_path = SAMPLES_DIR / f"{choice}.png"

    col1, col2 = st.columns([1, 1.4])
    with col1:
        img = Image.open(sample_path)
        st.image(img, caption=f"True label: {choice}", width=180)
    with col2:
        pixels = image_utils.preprocess_image(img, autocontrast=False)
        _show_prediction(pixels)


def render_upload() -> None:
    st.subheader("2 · Test with your own image")
    st.info(
        "The model was trained on tightly-cropped 28×28 grayscale hands. "
        "Uploads are auto-converted to that format, but real-world photos "
        "differ from the training distribution, so accuracy on arbitrary "
        "pictures is expected to be lower. See ANALYSIS.md for details.",
        icon="ℹ️",
    )
    uploaded = st.file_uploader(
        "Upload a hand-sign image", type=["png", "jpg", "jpeg", "bmp"]
    )
    if uploaded is None:
        return

    img = Image.open(uploaded)
    pixels = image_utils.preprocess_image(img, autocontrast=True)

    col1, col2, col3 = st.columns([1, 1, 1.4])
    with col1:
        st.image(img, caption="Uploaded", width=160)
    with col2:
        st.image(
            image_utils.array_to_image(pixels),
            caption="Preprocessed 28×28",
            width=160,
        )
    with col3:
        _show_prediction(pixels)


def main() -> None:
    st.title("🤟 Sign Language MNIST Classifier")
    st.caption(
        "Scaler → PCA(35) → MLP · lightweight pipeline (~0.48 MB) · "
        "hold-out test Macro-F1 ≈ 0.80"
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
- **Pipeline:** `StandardScaler → PCA(35 comp.) → MLPClassifier(128)`.
- **Honest metric:** the reported **Macro-F1 ≈ 0.80** comes from the
  independent hold-out **test set**, not cross-validation.
- **Why not the 1.0 CV score?** The dataset is built from augmented
  near-duplicates, so a random-split CV leaks copies of each validation
  image into training and reports a misleading perfect score. Details in
  `ANALYSIS.md`.
- **Common confusions:** morphologically similar signs (K↔U, T↔X, M↔N).
            """
        )


if __name__ == "__main__":
    main()
