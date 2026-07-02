# CONFIG.PY
"""
Central configuration for paths, model artifacts and label mappings.

Paths are anchored to the project root (the parent of ``src/``) so the
scripts and the Streamlit app work regardless of the current working
directory.
"""
from pathlib import Path

# --- Project layout -------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "input"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "report"

# --- Data files -----------------------------------------------------------
TRAINING_FILE = str(INPUT_DIR / "sign_mnist_train_folds.csv")
TRAIN_FILE = str(INPUT_DIR / "sign_mnist_train.csv")
TEST_FILE = str(INPUT_DIR / "sign_mnist_test.csv")

# --- Model artifacts ------------------------------------------------------
MODEL_OUTPUT = str(MODEL_DIR) + "/"          # kept for backward compatibility
TEST_OUTPUT = str(REPORT_DIR / "test_predictions.csv")
MODEL_FINAL_PATH = str(MODEL_DIR / "final_mlp_n35.bin")

# --- Hyperparameters ------------------------------------------------------
BEST_PARAMS = {"mlp": {"hidden_layer_sizes": (128,), "PCA": 35}}

# --- Image geometry -------------------------------------------------------
IMG_SIZE = 28
N_PIXELS = IMG_SIZE * IMG_SIZE  # 784

# --- Label mapping --------------------------------------------------------
# Sign Language MNIST encodes each letter A-Z as 0-25. 'J' (9) and 'Z' (25)
# are excluded because they require motion, leaving 24 static classes.
# This is the single source of truth for the label <-> letter mapping used
# by the CLI, the notebooks and the web app.
LABELS = {i: chr(ord("A") + i) for i in range(26) if i not in (9, 25)}
# {0:'A', 1:'B', ..., 8:'I', 10:'K', ..., 24:'Y'}  -> 24 classes
INDEX_TO_LETTER = LABELS
LETTER_TO_INDEX = {v: k for k, v in LABELS.items()}
