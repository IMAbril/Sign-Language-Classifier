# IMAGE_UTILS.PY
"""
Image pre-processing helpers that turn an arbitrary uploaded picture into the
28x28 grayscale, flattened representation the model was trained on.

The training images are tightly-cropped, centered grayscale hands where the
hand is bright against a darker background.  Real-world uploads rarely match
that distribution, so this module performs a best-effort normalisation and
the web app is explicit about the limitation.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

from src import config


def to_grayscale_array(img: Image.Image) -> Image.Image:
    """Convert a PIL image to single-channel grayscale."""
    return img.convert("L")


def preprocess_image(img: Image.Image, autocontrast: bool = True) -> np.ndarray:
    """Convert a PIL image into a (1, 784) float array in the 0-255 range.

    Steps: grayscale -> optional autocontrast -> resize to 28x28 -> flatten.
    The output matches the raw pixel layout of the Sign Language MNIST CSVs,
    so it can be fed directly to :func:`src.inference.predict`.
    """
    gray = to_grayscale_array(img)
    if autocontrast:
        # Stretch the histogram so uploads with poor lighting map closer to
        # the dataset's bright-hand-on-dark-background contrast.
        gray = ImageOps.autocontrast(gray)
    resized = gray.resize((config.IMG_SIZE, config.IMG_SIZE), Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.float64).reshape(1, config.N_PIXELS)
    return arr


def array_to_image(pixels) -> Image.Image:
    """Rebuild a 28x28 PIL image from a flat 784 pixel vector (for display)."""
    arr = np.asarray(pixels, dtype=np.uint8).reshape(config.IMG_SIZE, config.IMG_SIZE)
    return Image.fromarray(arr, mode="L")
