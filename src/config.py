"""
Central configuration for the FreshLens AI project.

Kept in one place so train.py and evaluate.py always agree on paths,
image size, split ratios, and the class <-> label_id mapping. If any
of these constants drift between training and evaluation, the model
will silently score against the wrong labels — so this file is the
single source of truth.
"""

from pathlib import Path

# ------------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------------
SEED = 42

# ------------------------------------------------------------------
# Paths (relative to the project root, i.e. where you run the scripts)
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "data" / "selected"
MODELS_PATH = PROJECT_ROOT / "models"
REPORTS_PATH = PROJECT_ROOT / "reports"

# ------------------------------------------------------------------
# Dataset
# ------------------------------------------------------------------
SELECTED_FRUITS = ["banana", "orange", "mango"]

# Fixed class -> integer id mapping. This MUST stay identical between
# training and evaluation. Order matches the one used to train the
# baseline CNN in the notebook.
LABEL_MAP = {
    "Fresh_Banana": 0,
    "Rotten_Banana": 1,
    "Fresh_Mango": 2,
    "Rotten_Mango": 3,
    "Fresh_Orange": 4,
    "Rotten_Orange": 5,
}
CLASS_NAMES = list(LABEL_MAP.keys())
NUM_CLASSES = len(LABEL_MAP)

# ------------------------------------------------------------------
# Image / training pipeline
# ------------------------------------------------------------------
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# Split ratios: 70% train / 15% val / 15% test (stratified)
TEST_SIZE = 0.30       # held out from the full dataset first
VAL_SPLIT_OF_TEMP = 0.50  # then split 50/50 into val / test

# ------------------------------------------------------------------
# Inference / demo app (used by src/predictor.py, app.py)
# ------------------------------------------------------------------
# Which saved model the Streamlit demo loads. Points at the MobileNetV2
# model saved by `python train.py --model mobilenet` (see MODEL_FILENAMES
# in train.py). Change this if you want the demo to serve the baseline
# CNN instead, or a specific --run-name'd model from a sweep.
MODEL_PATH = MODELS_PATH / "FreshLens_MobileNetV2.keras"

# Minimum top-1 probability for a prediction to be shown as a confident
# result in the UI; below this, predictor.predict() marks the result as
# `"supported": False` and app.py shows the "unsupported" card instead.
# 6 classes -> random guessing sits around 0.167, so 0.5 is already a
# meaningful bar. Tune this up/down once you see real confidence scores
# on your test set.
CONFIDENCE_THRESHOLD = 0.50

# ------------------------------------------------------------------
# Display text (used by src/ui.py — cosmetic only, no effect on the model)
# ------------------------------------------------------------------
PROJECT_NAME = "FreshLens AI"
PROJECT_DESCRIPTION = (
    "An AI-powered Computer Vision system that classifies fruit freshness "
    "(Fresh / Rotten) for banana, orange, and mango, to help automate "
    "quality inspection and reduce food waste in retail and warehouses."
)
MODEL_NAME = "MobileNetV2"
MODEL_TYPE = "Transfer Learning"

# PLACEHOLDERS — update these two with your real numbers once you've run
# `python evaluate.py --model-path models/FreshLens_MobileNetV2.keras --name mobilenet`
# (take Accuracy from reports/mobilenet_secondary_metrics.csv). Ships with a
# placeholder rather than a made-up number so it's obvious it needs updating.
MODEL_ACCURACY = "TBD"
DATASET_SIZE = "13,121 images"  # from the notebook's 70/15/15 split (9184+1968+1969)

SUPPORTED_FRUITS = [fruit.capitalize() for fruit in SELECTED_FRUITS]