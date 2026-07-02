"""Tests for the shared inference layer using the committed model + samples."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src import config, image_utils, inference

SAMPLES_DIR = config.PROJECT_ROOT / "assets" / "samples"


@pytest.fixture(scope="module")
def package():
    return inference.load_model(config.MODEL_FINAL_PATH)


def test_model_package_structure(package):
    assert set(package.keys()) == {"scaler", "pca", "classifier"}
    assert len(package["classifier"].classes_) == 24


def test_transform_output_shape(package):
    dummy = np.zeros((3, config.N_PIXELS))
    out = inference.transform(dummy, package)
    assert out.shape == (3, 35)  # PCA reduces to 35 components


def test_predict_returns_valid_letter(package):
    dummy = np.zeros(config.N_PIXELS)
    pred = inference.predict(dummy, package)
    assert pred.letter in config.LABELS.values()
    assert 0.0 <= pred.confidence <= 1.0
    assert len(pred.probabilities) == 24
    assert pred.probabilities[pred.letter] == pytest.approx(pred.confidence)


def test_probabilities_sum_to_one(package):
    pred = inference.predict(np.zeros(config.N_PIXELS), package)
    assert sum(pred.probabilities.values()) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("sample", sorted(SAMPLES_DIR.glob("*.png")))
def test_bundled_samples_classified_correctly(sample: Path, package):
    """Each bundled sample should be classified as its own letter."""
    expected = sample.stem
    img = Image.open(sample)
    pixels = image_utils.preprocess_image(img, autocontrast=False)
    pred = inference.predict(pixels, package)
    assert pred.letter == expected


def test_invalid_pixel_count_raises(package):
    with pytest.raises(ValueError):
        inference.predict(np.zeros(100), package)
