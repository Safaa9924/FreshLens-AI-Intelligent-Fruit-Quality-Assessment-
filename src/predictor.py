# ============================================================
# FreshLens AI — Predictor
# ============================================================
"""
Loads the FreshLens MobileNetV2 model and runs inference on
preprocessed image arrays.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, TypedDict

import numpy as np
import tensorflow as tf
from numpy.typing import NDArray

from src.config import CLASS_NAMES, CONFIDENCE_THRESHOLD, MODEL_PATH

# "class" is a reserved word, so the TypedDict is built with the functional
# syntax below. The key stays "class" (not "class_name") on purpose, so this
# remains a drop-in replacement for existing app code doing result["class"].
PredictionResult = TypedDict(
    "PredictionResult",
    {
        "supported": bool,
        "class": str,
        "confidence": float,
        "probabilities": Dict[str, float],
    },
)


@lru_cache(maxsize=1)
def get_model() -> tf.keras.Model:
    """
    Load and cache the FreshLens model.

    Using a lazy, cached loader (instead of loading at import time)
    keeps module import fast/side-effect-free and means the model is
    only ever loaded once per process, however many times this module
    is imported.
    """
    return tf.keras.models.load_model(MODEL_PATH)


def predict(image_array: NDArray[np.float32]) -> PredictionResult:
    """
    Run inference on a preprocessed image batch.

    Args:
        image_array: Array of shape (1, H, W, 3), as produced by
            `preprocessing.preprocess_image`.

    Returns:
        A dict with:
            - supported: whether confidence met CONFIDENCE_THRESHOLD
            - class_name: the predicted class label
            - confidence: the top prediction's probability (0-1)
            - probabilities: all class probabilities, sorted descending
    """
    model = get_model()

    prediction = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(prediction))
    confidence = float(np.max(prediction))
    predicted_class = CLASS_NAMES[predicted_index]

    probabilities = {
        CLASS_NAMES[i]: float(prediction[i]) for i in range(len(CLASS_NAMES))
    }
    probabilities = dict(
        sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    )

    return {
        "supported": confidence >= CONFIDENCE_THRESHOLD,
        "class": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities,
    }