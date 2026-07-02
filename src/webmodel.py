# WEBMODEL.PY
"""
Dependency-light inference used by the in-browser (stlite / Pyodide) build.

Instead of unpickling the scikit-learn model in the browser (heavy wheel +
version-compatibility risk), the trained pipeline is exported to a plain
``.npz`` of weights by ``scripts/export_model.py`` and the forward pass is
reimplemented here in pure NumPy.

The production model is ``StandardScaler -> PCA(35) -> MLP(128, relu) ->
softmax``, so the forward pass is:

    z = (x - scaler_mean) / scaler_scale
    p = (z - pca_mean) @ pca_components.T          # -> 35 dims
    h = relu(p @ W1 + b1)                          # -> 128 dims
    o = h @ W2 + b2                                # -> 24 logits
    softmax(o)

This module has no scikit-learn / joblib dependency, only NumPy.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from src import config


class WebPrediction(NamedTuple):
    label: int
    letter: str
    confidence: float
    probabilities: dict[str, float]


def load_params(path: str) -> dict:
    """Load the exported weight archive into a plain dict of numpy arrays."""
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def predict_proba(images, params: dict) -> np.ndarray:
    """Return class probabilities (n_samples, 24) for flattened 784-px images."""
    x = np.asarray(images, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if x.shape[1] != config.N_PIXELS:
        raise ValueError(
            f"Expected {config.N_PIXELS} pixels per image, got {x.shape[1]}."
        )

    z = (x - params["scaler_mean"]) / params["scaler_scale"]
    p = (z - params["pca_mean"]) @ params["pca_components"].T
    h = _relu(p @ params["W1"] + params["b1"])
    logits = h @ params["W2"] + params["b2"]
    return _softmax(logits)


def predict(image, params: dict) -> WebPrediction:
    """Classify a single flattened image into a letter with probabilities."""
    proba = predict_proba(image, params)[0]
    classes = params["classes"]
    best = int(np.argmax(proba))
    label = int(classes[best])
    probabilities = {
        config.INDEX_TO_LETTER[int(c)]: float(pr) for c, pr in zip(classes, proba)
    }
    return WebPrediction(
        label=label,
        letter=config.INDEX_TO_LETTER[label],
        confidence=float(proba[best]),
        probabilities=probabilities,
    )
