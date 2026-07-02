# PREDICT_TEST.PY
"""
Generate predictions on test.csv using a trained final model package.

Delegates model loading and the scaler -> PCA -> classifier transform to
``src.inference`` so the CLI and the web app share a single code path.
"""
import argparse
import os

import pandas as pd
from sklearn import metrics

from src import config, inference


def predict_test(model_path):
    """Load model package, transform test data, and save predictions to CSV."""
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return

    package = inference.load_model(model_path)

    # Read and prepare test data
    df_test = pd.read_csv(config.TEST_FILE)
    X_test = df_test.drop("label", axis=1).values
    y_test = df_test["label"].values

    # Run inference through the shared pipeline
    y_preds = inference.predict_batch(X_test, package)

    # Report honest hold-out metrics (the trustworthy signal for this dataset)
    macro_f1 = metrics.f1_score(y_test, y_preds, average="macro")
    accuracy = metrics.accuracy_score(y_test, y_preds)
    print(f"Hold-out test  accuracy: {accuracy:.4f}")
    print(f"Hold-out test  macro-F1: {macro_f1:.4f}")

    # Save results for later evaluation in the notebook
    submission = pd.DataFrame({"true_label": y_test, "prediction": y_preds})
    os.makedirs(os.path.dirname(config.TEST_OUTPUT), exist_ok=True)
    submission.to_csv(config.TEST_OUTPUT, index=False)
    print(f"Predictions saved to {config.TEST_OUTPUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict on test set using a trained model package."
    )
    parser.add_argument(
        "--model_path",
        default=config.MODEL_FINAL_PATH,
        help="Path to the .bin model file",
    )
    args = parser.parse_args()

    predict_test(model_path=args.model_path)
