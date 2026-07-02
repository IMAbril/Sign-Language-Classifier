#!/usr/bin/env python3
"""
Generate the bundled demo images under ``assets/samples/``.

For each of the 24 letters it picks one example from the hold-out test set
that the production model classifies correctly, and saves it as a 28x28 PNG
named ``<letter>.png`` (e.g. ``A.png``).  These images let the Streamlit
demo and the test suite run without the (gitignored) full dataset.

Requires ``input/sign_mnist_test.csv`` to be present. Run:

    python -m scripts.generate_samples
"""
import pandas as pd

from src import config, image_utils, inference


def main() -> None:
    out_dir = config.PROJECT_ROOT / "assets" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.TEST_FILE)
    package = inference.load_model(config.MODEL_FINAL_PATH)

    saved = 0
    for label, letter in config.INDEX_TO_LETTER.items():
        subset = df[df.label == label]
        for _, row in subset.iterrows():
            pixels = row.drop("label").values.reshape(1, -1)
            pred = inference.predict(pixels, package)
            if pred.label == label:
                img = image_utils.array_to_image(pixels)
                img.save(out_dir / f"{letter}.png")
                saved += 1
                break
        else:
            # Fallback: save the first available example even if misclassified
            row = subset.iloc[0]
            img = image_utils.array_to_image(row.drop("label").values)
            img.save(out_dir / f"{letter}.png")
            saved += 1

    print(f"Saved {saved} sample images to {out_dir}")


if __name__ == "__main__":
    main()
