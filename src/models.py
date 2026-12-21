"""
Model builders for FreshLens AI.

Two architectures, matching Phase 2 (baseline) and Phase 3 (transfer
learning) of the notebook:

  - build_baseline_cnn(): small CNN from scratch.
  - build_mobilenet(): MobileNetV2 backbone (frozen, ImageNet weights)
    + a classification head.

Both models include their own rescaling/preprocessing as the first
layer, so callers can feed raw [0, 255] float images straight from
dataset.load_image() into either model.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from src import config


def build_baseline_cnn(num_classes: int = config.NUM_CLASSES,
                        image_size=config.IMAGE_SIZE) -> tf.keras.Model:
    """Small CNN from scratch (Phase 2 baseline)."""
    model = tf.keras.Sequential([
        layers.Input(shape=(*image_size, 3)),
        layers.Rescaling(1.0 / 255),

        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),

        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ], name="baseline_cnn")

    return model


def build_mobilenet(num_classes: int = config.NUM_CLASSES,
                     image_size=config.IMAGE_SIZE,
                     dropout: float = 0.30,
                     fine_tune: bool = False) -> tf.keras.Model:
    """MobileNetV2 transfer-learning model (Phase 3)."""
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(*image_size, 3),
    )
    base_model.trainable = fine_tune

    inputs = layers.Input(shape=(*image_size, 3))
    x = preprocess_input(inputs)          # raw [0,255] -> [-1,1], actually applied here
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs, name="freshlens_mobilenetv2")
    return model


OPTIMIZERS = {
    "adam": tf.keras.optimizers.Adam,
    "rmsprop": tf.keras.optimizers.RMSprop,
    "sgd": tf.keras.optimizers.SGD,
}


def build_optimizer(name: str, learning_rate: float):
    name = name.lower()
    if name not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer '{name}'. Choose from {list(OPTIMIZERS)}.")
    return OPTIMIZERS[name](learning_rate=learning_rate)


def compile_model(model: tf.keras.Model, learning_rate: float = 1e-3, optimizer: str = "adam"):
    model.compile(
        optimizer=build_optimizer(optimizer, learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def default_callbacks():
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True,
    )
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.2, patience=2, min_lr=1e-6,
    )
    return [early_stop, reduce_lr]