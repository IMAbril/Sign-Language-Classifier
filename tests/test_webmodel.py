"""Parity tests: the pure-numpy web model must match the scikit-learn pipeline."""
import numpy as np
import pytest
from PIL import Image

from scripts.export_model import export_model
from src import config, image_utils, inference, webmodel

SAMPLES_DIR = config.PROJECT_ROOT / "assets" / "samples"


@pytest.fixture(scope="module")
def params(tmp_path_factory):
    """Export the committed .bin to an .npz and load the numpy params."""
    out = tmp_path_factory.mktemp("model") / "model.npz"
    export_model(str(out))
    return webmodel.load_params(str(out))


@pytest.fixture(scope="module")
def package():
    return inference.load_model(config.MODEL_FINAL_PATH)


def test_param_shapes(params):
    assert params["pca_components"].shape == (35, 784)
    assert params["W1"].shape == (35, 128)
    assert params["W2"].shape == (128, 24)
    assert params["classes"].shape == (24,)


def test_probabilities_sum_to_one(params):
    proba = webmodel.predict_proba(np.zeros(config.N_PIXELS), params)
    assert proba.shape == (1, 24)
    assert proba.sum() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("sample", sorted(SAMPLES_DIR.glob("*.png")))
def test_numpy_matches_sklearn(sample, params, package):
    """Same prediction and near-identical probabilities as the sklearn model."""
    pixels = image_utils.preprocess_image(Image.open(sample), autocontrast=False)

    np_pred = webmodel.predict(pixels, params)
    sk_pred = inference.predict(pixels, package)
    assert np_pred.letter == sk_pred.letter
    assert np_pred.letter == sample.stem  # bundled samples are self-consistent

    np_proba = webmodel.predict_proba(pixels, params)[0]
    sk_proba = package["classifier"].predict_proba(
        inference.transform(pixels, package)
    )[0]
    assert np.allclose(np_proba, sk_proba, atol=1e-4)
