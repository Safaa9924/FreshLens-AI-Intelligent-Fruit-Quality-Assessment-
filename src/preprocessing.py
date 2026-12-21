# ============================================================
# FreshLens AI — Image Preprocessing
# ============================================================
"""
Prepares a raw PIL image for inference by the FreshLens model:
RGB conversion, resizing, and batching.

NOTE: pixel values are kept in [0, 255] (NOT divided by 255) on purpose.
Both models (see src/models.py) do their own normalization as their first
layer — `Rescaling(1/255)` for the baseline CNN, `preprocess_input`
(which maps [0,255] -> [-1,1]) for MobileNetV2 — so they expect raw
pixel values. Pre-scaling here would double-normalize and silently
break predictions.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from src.config import IMAGE_SIZE


def preprocess_image(image: Image.Image) -> NDArray[np.float32]:
    """
    Convert a PIL image into a model-ready batched array.

    Args:
        image: A PIL Image in any mode (RGB, RGBA, grayscale, etc.).

    Returns:
        A float32 numpy array of shape (1, H, W, 3), pixel values in
        [0, 255] (the model handles normalization internally), ready
        to feed into `model.predict`.

    Raises:
        TypeError: If `image` is not a PIL Image instance.
    """
    if not isinstance(image, Image.Image):
        raise TypeError(f"Expected a PIL.Image.Image, got {type(image).__name__}")

    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    array = np.asarray(image, dtype="float32")  # kept in [0, 255] on purpose, see module docstring
    array = np.expand_dims(array, axis=0)

    return array