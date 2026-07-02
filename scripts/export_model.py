#!/usr/bin/env python3
"""
Export the serialized scikit-learn pipeline to a plain NumPy ``.npz`` so the
in-browser (stlite) build can run inference without scikit-learn.

Reads ``models/final_mlp_n35.bin`` ({'scaler', 'pca', 'classifier'}) and writes
the scaler / PCA / MLP weights as flat arrays. Run:

    python -m scripts.export_model [output_path]

Default output: ``models/model.npz``.
"""
import sys

import numpy as np

from src import config, inference


def export_model(output_path: str, model_path: str | None = None) -> str:
    package = inference.load_model(model_path or config.MODEL_FINAL_PATH)
    scaler = package["scaler"]
    pca = package["pca"]
    clf = package["classifier"]

    if clf.activation != "relu" or clf.out_activation_ != "softmax":
        raise ValueError(
            "export_model assumes a relu hidden layer and softmax output; "
            f"got activation={clf.activation}, out={clf.out_activation_}."
        )
    if len(clf.coefs_) != 2:
        raise ValueError(
            f"export_model assumes a single hidden layer; got {len(clf.coefs_)} weight matrices."
        )

    np.savez_compressed(
        output_path,
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_scale=scaler.scale_.astype(np.float32),
        pca_mean=pca.mean_.astype(np.float32),
        pca_components=pca.components_.astype(np.float32),
        W1=clf.coefs_[0].astype(np.float32),
        b1=clf.intercepts_[0].astype(np.float32),
        W2=clf.coefs_[1].astype(np.float32),
        b2=clf.intercepts_[1].astype(np.float32),
        classes=clf.classes_.astype(np.int64),
    )
    print(f"Exported model weights to {output_path}")
    return output_path


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else str(config.MODEL_DIR / "model.npz")
    export_model(out)
