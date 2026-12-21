"""
FreshLens AI — evaluation script.

Loads a saved model and runs it against the held-out test split
(rebuilt with the same seed/stratification used in training, so it is
exactly the split the model never saw), then reports accuracy,
precision, recall, F1, a classification report, a confusion matrix,
and a grid of the worst misclassified samples.

Usage
-----
    python evaluate.py --model-path models/baseline_cnn.keras --name baseline
    python evaluate.py --model-path models/FreshLens_MobileNetV2.keras --name mobilenet

Outputs
-------
    reports/<name>_classification_report.txt
    reports/<name>_confusion_matrix.png
    reports/<name>_misclassified.png
"""

import argparse
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")  # safe for headless environments
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src import config
from src.dataset import build_all_datasets


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained FreshLens AI model.")
    parser.add_argument("--model-path", required=True, help="Path to a saved .keras model.")
    parser.add_argument("--name", default="model", help="Label used for saved report filenames.")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--num-misclassified", type=int, default=12,
                         help="How many misclassified samples to plot.")
    return parser.parse_args()


def compute_metrics(model: tf.keras.Model, test_ds: tf.data.Dataset) -> dict:
    """Run predictions over a test tf.data.Dataset and compute headline metrics."""
    y_true, y_pred = [], []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted"),
        "recall": recall_score(y_true, y_pred, average="weighted"),
        "f1": f1_score(y_true, y_pred, average="weighted"),
    }


def measure_inference_latency(model: tf.keras.Model, test_ds: tf.data.Dataset,
                               num_samples: int = 100) -> float:
    """Average single-image inference latency in milliseconds.

    Runs one warm-up batch first (first call always includes graph-tracing
    overhead in TF, which would otherwise skew the average), then times
    predictions on up to `num_samples` test images.
    """
    sample_images = []
    for images, _ in test_ds:
        sample_images.extend(images.numpy())
        if len(sample_images) >= num_samples:
            break
    sample_images = np.array(sample_images[:num_samples])

    # warm-up (build the graph / trace the function once, untimed)
    _ = model.predict(sample_images[:1], verbose=0)

    start = time.perf_counter()
    _ = model.predict(sample_images, verbose=0)
    elapsed = time.perf_counter() - start

    return (elapsed / len(sample_images)) * 1000  # ms/image


def save_confusion_matrix(y_true, y_pred, class_names, out_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_misclassified_grid(model, test_ds, class_names, num_samples, out_path):
    y_true, y_pred, confidences, images_list = [], [], [], []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))
        confidences.extend(np.max(preds, axis=1))
        images_list.extend(images.numpy())

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    confidences, images_list = np.array(confidences), np.array(images_list)

    wrong_indices = np.where(y_true != y_pred)[0]
    if len(wrong_indices) == 0:
        print("No misclassified samples on the test set.")
        return

    n = min(num_samples, len(wrong_indices))
    cols = 4
    rows = (n + cols - 1) // cols
    plt.figure(figsize=(4 * cols, 3 * rows))

    for i, idx in enumerate(wrong_indices[:n]):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(images_list[idx].astype("uint8"))
        plt.title(
            f"True: {class_names[y_true[idx]]}\n"
            f"Pred: {class_names[y_pred[idx]]}\n"
            f"{confidences[idx] * 100:.1f}%",
            fontsize=9,
        )
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"{len(wrong_indices)}/{len(y_true)} misclassified "
          f"({len(wrong_indices) / len(y_true) * 100:.2f}% error rate)")


def main():
    args = parse_args()
    config.REPORTS_PATH.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {args.model_path} ...")
    model = tf.keras.models.load_model(args.model_path)

    print("Rebuilding the held-out test split ...")
    (_, _, test_ds), (_, _, test_df) = build_all_datasets(
        batch_size=args.batch_size, seed=args.seed,
    )
    print(f"Test set: {len(test_df)} images")

    metrics = compute_metrics(model, test_ds)
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-score : {metrics['f1']:.4f}")

    latency_ms = measure_inference_latency(model, test_ds)
    print(f"Inference latency: {latency_ms:.2f} ms/image")

    report = classification_report(
        metrics["y_true"], metrics["y_pred"], target_names=config.CLASS_NAMES,
    )
    print(report)

    report_path = config.REPORTS_PATH / f"{args.name}_classification_report.txt"
    report_path.write_text(report)
    print(f"Classification report saved to {report_path}")

    import pandas as pd
    secondary_path = config.REPORTS_PATH / f"{args.name}_secondary_metrics.csv"
    pd.DataFrame({
        "Model": [args.name],
        "Accuracy": [metrics["accuracy"]],
        "Precision": [metrics["precision"]],
        "Recall": [metrics["recall"]],
        "F1-score": [metrics["f1"]],
        "Inference Latency (ms/image)": [round(latency_ms, 2)],
    }).to_csv(secondary_path, index=False)
    print(f"Secondary metrics (incl. latency) saved to {secondary_path}")

    cm_path = config.REPORTS_PATH / f"{args.name}_confusion_matrix.png"
    save_confusion_matrix(metrics["y_true"], metrics["y_pred"], config.CLASS_NAMES, cm_path)
    print(f"Confusion matrix saved to {cm_path}")

    misclassified_path = config.REPORTS_PATH / f"{args.name}_misclassified.png"
    save_misclassified_grid(
        model, test_ds, config.CLASS_NAMES, args.num_misclassified, misclassified_path,
    )
    print(f"Misclassified samples grid saved to {misclassified_path}")


if __name__ == "__main__":
    main()