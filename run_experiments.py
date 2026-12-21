"""
FreshLens AI — systematic hyperparameter sweep.

Phase 3 of the assignment explicitly asks for "systematic hyperparameter
tuning (learning rate schedules, batch size, optimizer choices)". This
script runs a small, defined grid of configs (each via train.py) and logs
every run into reports/hyperparameter_search.csv, so the comparison table
required for the report is generated automatically instead of by hand.

Usage
-----
    python run_experiments.py --model baseline
    python run_experiments.py --model mobilenet --epochs 8   # smaller epochs while sweeping

Each config trains for `--epochs` (kept short since this is a *search*,
not the final run) and appends one row to reports/hyperparameter_search.csv.
Once you've picked a winner, retrain it properly with train.py directly
using the full epoch budget.
"""

import argparse
import subprocess
import sys

import pandas as pd

from src import config

# Small, defensible grid — 6 hand-picked configs (not a full factorial):
# adam at two learning rates and two batch sizes, plus rmsprop and sgd for
# comparison. Trim or extend this if you're short on / have extra compute time.
GRID = [
    {"optimizer": "adam", "learning_rate": 1e-3, "batch_size": 32},
    {"optimizer": "adam", "learning_rate": 1e-4, "batch_size": 32},
    {"optimizer": "adam", "learning_rate": 1e-3, "batch_size": 16},
    {"optimizer": "rmsprop", "learning_rate": 1e-3, "batch_size": 32},
    {"optimizer": "rmsprop", "learning_rate": 1e-4, "batch_size": 32},
    {"optimizer": "sgd", "learning_rate": 1e-2, "batch_size": 32},
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run a hyperparameter sweep for FreshLens AI.")
    parser.add_argument("--model", choices=["baseline", "mobilenet"], default="baseline")
    parser.add_argument("--epochs", type=int, default=8,
                         help="Epochs per sweep run (short on purpose — this is a search).")
    parser.add_argument("--seed", type=int, default=config.SEED)
    return parser.parse_args()


def main():
    args = parse_args()

    for i, cfg in enumerate(GRID, start=1):
        run_name = (
            f"{args.model}_sweep{i:02d}_"
            f"{cfg['optimizer']}_lr{cfg['learning_rate']}_bs{cfg['batch_size']}"
        )
        print(f"\n{'=' * 70}\nRun {i}/{len(GRID)}: {run_name}\n{'=' * 70}")

        cmd = [
            sys.executable, "train.py",
            "--model", args.model,
            "--epochs", str(args.epochs),
            "--optimizer", cfg["optimizer"],
            "--learning-rate", str(cfg["learning_rate"]),
            "--batch-size", str(cfg["batch_size"]),
            "--seed", str(args.seed),
            "--run-name", run_name,
        ]
        subprocess.run(cmd, check=True)

    sweep_log_path = config.REPORTS_PATH / "hyperparameter_search.csv"
    if sweep_log_path.exists():
        results = pd.read_csv(sweep_log_path)
        results_this_model = results[results["Model"] == args.model]
        print("\nSweep complete. Results sorted by F1-score:")
        print(
            results_this_model
            .sort_values("F1-score", ascending=False)
            .to_string(index=False)
        )
        print(f"\nFull log: {sweep_log_path}")


if __name__ == "__main__":
    main()