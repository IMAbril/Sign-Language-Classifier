"""Tests for image pre-processing helpers."""
import numpy as np
from PIL import Image

from src import config, image_utils


def _dummy_rgb(size=(64, 48)):
    rng = np.random.default_rng(0)
    data = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(data, mode="RGB")


def test_preprocess_shape_and_range():
    arr = image_utils.preprocess_image(_dummy_rgb())
    assert arr.shape == (1, config.N_PIXELS)
    assert arr.min() >= 0.0
    assert arr.max() <= 255.0


def test_preprocess_accepts_grayscale():
    gray = _dummy_rgb().convert("L")
    arr = image_utils.preprocess_image(gray)
    assert arr.shape == (1, config.N_PIXELS)


def test_array_to_image_roundtrip():
    flat = (np.arange(config.N_PIXELS) % 256).astype(np.uint8)
    img = image_utils.array_to_image(flat)
    assert img.size == (config.IMG_SIZE, config.IMG_SIZE)
    assert img.mode == "L"
    back = np.asarray(img).reshape(config.N_PIXELS)
    assert np.array_equal(back, flat)
