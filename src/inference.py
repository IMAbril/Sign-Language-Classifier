# INFERENCE.PY
"""
Reusable inference layer shared by the CLI (`predict_test.py`) and the
Streamlit web app (`app.py`).

A saved model is a *package* dict with three components that must be applied
in order:  ``scaler`` -> ``pca`` -> ``classifier``.  Centralising the
loading and transform logic here removes the duplication that previously
lived in ``predict_test.py`` and guarantees the web app and the CLI produce
identical predictions.
"""
from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import joblib
import numpy as np

from src import config


class Prediction(NamedTuple):
    """Result of classifying a single image."""

    label: int          # numeric class (0-24, matching the dataset encoding)
    letter: str         # human-readable letter, e.g. "A"
    confidence: float   # probability of the predicted class (0-1)
    probabilities: dict[str, float]  # letter -> probability, all classes


def load_model(path: str | None = None) -> dict:
    """Load a serialized model package ({'scaler', 'pca', 'classifier'})."""
    model_path = path or config.MODEL_FINAL_PATH
    return joblib.load(model_path)


@lru_cache(maxsize=1)
def get_default_model() -> dict:
    """Load (and cache) the final production model shipped with the repo."""
    return load_model(config.MODEL_FINAL_PATH)


def _to_matrix(images) -> np.ndarray:
    """Coerce input into a 2D float array of shape (n_samples, 784)."""
    arr = np.asarray(images, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != config.N_PIXELS:
        raise ValueError(
            f"Expected {config.N_PIXELS} pixels per image, got {arr.shape[1]}."
        )
    return arr


def transform(images, package: dict | None = None) -> np.ndarray:
    """Apply scaler -> PCA to raw flattened pixel data."""
    pkg = package or get_default_model()
    X = _to_matrix(images)
    X_scaled = pkg["scaler"].transform(X)
    return pkg["pca"].transform(X_scaled)


def predict_batch(images, package: dict | None = None) -> np.ndarray:
    """Return numeric class predictions for a batch of flattened images."""
    pkg = package or get_default_model()
    return pkg["classifier"].predict(transform(images, pkg))


def predict(image, package: dict | None = None) -> Prediction:
    """Classify a single flattened image (784 values) into a letter."""
    pkg = package or get_default_model()
    X_pca = transform(image, pkg)
    clf = pkg["classifier"]
    classes = clf.classes_

    proba = clf.predict_proba(X_pca)[0]
    best_idx = int(np.argmax(proba))
    label = int(classes[best_idx])
    probabilities = {
        config.INDEX_TO_LETTER[int(c)]: float(p)
        for c, p in zip(classes, proba)
    }
    return Prediction(
        label=label,
        letter=config.INDEX_TO_LETTER[label],
        confidence=float(proba[best_idx]),
        probabilities=probabilities,
    )
