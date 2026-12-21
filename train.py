"""
FreshLens AI — training script.

Trains either the baseline CNN (Phase 2) or the MobileNetV2
transfer-learning model (Phase 3) on the fruit freshness dataset,
then saves the model, training history, and test-set metrics.

Usage
-----
    python train.py --model baseline
    python train.py --model mobilenet --epochs 15
    python train.py --model mobilenet --epochs 10 --fine-tune

Outputs
-------
    models/<model_name>.keras
    reports/<model_name>_history.csv
    reports/<model_name>_results.csv
"""

import argparse
import os
import time

import pandas as pd
import tensorflow as tf

from src import config
from src.dataset import build_all_datasets
from src.models import build_baseline_cnn, build_mobilenet, compile_model, default_callbacks
from evaluate import compute_metrics, measure_inference_latency  # shared eval code, see evaluate.py

MODEL_FILENAMES = {
    "baseline": "baseline_cnn.keras",
    "mobilenet": "FreshLens_MobileNetV2.keras",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train a FreshLens AI model.")
    parser.add_argument(
        "--model", choices=["baseline", "mobilenet"], default="baseline",
        help="Which architecture to train.",
    )
    parser.add_argument("--epochs", type=int, default=None,
                         help="Number of epochs (default: 20 for baseline, 15 for mobilenet).")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--optimizer", choices=["adam", "rmsprop", "sgd"], default="adam")
    parser.add_argument("--fine-tune", action="store_true",
                         help="(mobilenet only) unfreeze the backbone for fine-tuning.")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--run-name", default=None,
                         help="Optional tag for output filenames (useful when running a "
                              "hyperparameter sweep so runs don't overwrite each other). "
                              "Defaults to --model.")
    return parser.parse_args()


def main():
    args = parse_args()

    tf.random.set_seed(args.seed)
    config.MODELS_PATH.mkdir(parents=True, exist_ok=True)
    config.REPORTS_PATH.mkdir(parents=True, exist_ok=True)

    print(f"Building datasets from {config.DATASET_PATH} ...")
    (train_ds, val_ds, test_ds), (train_df, val_df, test_df) = build_all_datasets(
        batch_size=args.batch_size, seed=args.seed,
    )
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    run_name = args.run_name or args.model

    if args.model == "baseline":
        model = build_baseline_cnn()
        epochs = args.epochs or 20
    else:
        model = build_mobilenet(fine_tune=args.fine_tune)
        epochs = args.epochs or 15

    compile_model(model, learning_rate=args.learning_rate, optimizer=args.optimizer)
    model.summary()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=default_callbacks(),
    )

    # Use a fixed filename per architecture for the "canonical" saved model
    # (what evaluate.py's README examples point at), but keep a run-tagged
    # copy of the metrics/history so a sweep doesn't overwrite earlier runs.
    model_filename = MODEL_FILENAMES[args.model]
    model_path = config.MODELS_PATH / model_filename
    model.save(model_path)
    print(f"Model saved to {model_path}")

    history_path = config.REPORTS_PATH / f"{run_name}_history.csv"
    pd.DataFrame(history.history).to_csv(history_path, index=False)
    print(f"Training history saved to {history_path}")

    print("Evaluating on the held-out test set ...")
    metrics = compute_metrics(model, test_ds)
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    latency_ms = measure_inference_latency(model, test_ds)

    results = pd.DataFrame({
        "Run": [run_name],
        "Model": [args.model],
        "Optimizer": [args.optimizer],
        "Learning Rate": [args.learning_rate],
        "Batch Size": [args.batch_size],
        "Epochs Trained": [len(history.history["loss"])],
        "Accuracy": [metrics["accuracy"]],
        "Precision": [metrics["precision"]],
        "Recall": [metrics["recall"]],
        "F1-score": [metrics["f1"]],
        "Model Size (MB)": [round(model_size_mb, 2)],
        "Inference Latency (ms/image)": [round(latency_ms, 2)],
    })

    results_path = config.REPORTS_PATH / f"{run_name}_results.csv"
    results.to_csv(results_path, index=False)
    print(f"Results saved to {results_path}")
    print(results.to_string(index=False))

    # Also append to a running sweep log so every run --run-name'd stays visible
    # in one place for the hyperparameter comparison table.
    sweep_log_path = config.REPORTS_PATH / "hyperparameter_search.csv"
    if sweep_log_path.exists():
        existing = pd.read_csv(sweep_log_path)
        combined = pd.concat([existing, results], ignore_index=True)
    else:
        combined = results
    combined.to_csv(sweep_log_path, index=False)
    print(f"Appended run to sweep log: {sweep_log_path}")


if __name__ == "__main__":
    main()