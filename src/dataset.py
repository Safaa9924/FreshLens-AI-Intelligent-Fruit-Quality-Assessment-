"""
Data pipeline for FreshLens AI.

This module reproduces exactly what the "Phase 1: Problem Definition &
Data Pipeline" section of the notebook does:
  1. Build a metadata DataFrame from the raw image folders.
  2. Stratified 70/15/15 train/val/test split.
  3. A tf.data pipeline with resizing, normalization, and augmentation.

NOTE (fix vs. the notebook): `load_image` here returns pixels in
[0, 255] instead of pre-dividing by 255. Rescaling is now done inside
each model (see models.py) because MobileNetV2's `preprocess_input`
expects raw [0, 255] input and scales it to [-1, 1] itself. In the
notebook, images were divided by 255 in `load_image` AND passed
through `preprocess_input` was computed but never actually applied
to the tensor fed into the backbone -- so the two models need
different normalization, which is why it's handled per-model here
rather than in the shared loader.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from src import config

AUTOTUNE = tf.data.AUTOTUNE

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.1),
], name="data_augmentation")


def build_metadata_dataframe(dataset_path: Path = config.DATASET_PATH,
                              fruits=config.SELECTED_FRUITS) -> pd.DataFrame:
    """Walk data/raw/Unified_Dataset/<fruit>/<fresh|rotten>/*.jpg into a DataFrame."""
    records = []
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}

    for fruit in fruits:
        for quality in ["fresh", "rotten"]:
            folder = dataset_path / fruit / quality

            if not folder.exists():
                raise FileNotFoundError(
                    f"Expected folder not found: {folder}. "
                    f"Check DATASET_PATH in src/config.py."
                )

            for image_name in sorted(os.listdir(folder)):
                # Skip non-image files (Thumbs.db, desktop.ini, .ipynb_checkpoints, etc.)
                # tf.image.decode_image only supports JPEG/PNG/GIF/BMP, so anything else
                # here would crash training regardless of the extension check below.
                if Path(image_name).suffix.lower() not in valid_extensions:
                    continue

                records.append({
                    "fruit": fruit.capitalize(),
                    "quality": quality.capitalize(),
                    "label": f"{quality.capitalize()}_{fruit.capitalize()}",
                    "image_path": str(folder / image_name),
                })

    df = pd.DataFrame(records)
    df["label_id"] = df["label"].map(config.LABEL_MAP)

    if df["label_id"].isna().any():
        unknown = df.loc[df["label_id"].isna(), "label"].unique()
        raise ValueError(f"Found labels not present in LABEL_MAP: {unknown}")

    return df


def split_dataset(df: pd.DataFrame, seed: int = config.SEED):
    """Stratified 70/15/15 train/val/test split (matches the notebook)."""
    train_df, temp_df = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        stratify=df["label_id"],
        random_state=seed,
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=config.VAL_SPLIT_OF_TEMP,
        stratify=temp_df["label_id"],
        random_state=seed,
    )

    return train_df, val_df, test_df


def load_image(image_path, label):
    """Read, decode, and resize an image. Pixels stay in [0, 255] (float32)."""
    image = tf.io.read_file(image_path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.resize(image, config.IMAGE_SIZE)
    image = tf.cast(image, tf.float32)
    image.set_shape([*config.IMAGE_SIZE, 3])
    return image, label


def make_dataset(dataframe: pd.DataFrame, training: bool = False,
                  batch_size: int = config.BATCH_SIZE, seed: int = config.SEED):
    """Build a batched, prefetched tf.data.Dataset from a metadata DataFrame."""
    paths = dataframe["image_path"].values
    labels = dataframe["label_id"].values.astype(np.int32)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)

    if training:
        ds = ds.map(lambda x, y: (data_augmentation(x), y), num_parallel_calls=AUTOTUNE)
        ds = ds.shuffle(buffer_size=len(dataframe), seed=seed)

    ds = ds.batch(batch_size)
    ds = ds.prefetch(AUTOTUNE)
    return ds


def build_all_datasets(batch_size: int = config.BATCH_SIZE, seed: int = config.SEED):
    """Convenience wrapper: metadata -> split -> three tf.data datasets."""
    df = build_metadata_dataframe()
    train_df, val_df, test_df = split_dataset(df, seed=seed)

    train_ds = make_dataset(train_df, training=True, batch_size=batch_size, seed=seed)
    val_ds = make_dataset(val_df, training=False, batch_size=batch_size, seed=seed)
    test_ds = make_dataset(test_df, training=False, batch_size=batch_size, seed=seed)

    return (train_ds, val_ds, test_ds), (train_df, val_df, test_df)