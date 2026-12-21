# FreshLens AI — Intelligent Fruit Quality Assessment

Computer vision system that classifies **Banana**, **Orange**, and **Mango**
images into **Fresh** or **Rotten** (6 classes total), to automate quality
inspection in smart retail environments.

## Project Structure

```
FreshLens-AI/
├── data/
│   └── raw/
│       └── Unified_Dataset/
│           ├── banana/{fresh,rotten}/
│           ├── orange/{fresh,rotten}/
│           └── mango/{fresh,rotten}/
├── models/                     # saved .keras models (created by train.py)
├── reports/                    # metrics, plots, history (created by scripts)
├── notebooks/
│   └── FreshLens.ipynb         # original exploratory / experimentation notebook
├── src/
│   ├── config.py               # paths, image size, label map, split ratios
│   ├── dataset.py               # metadata build, stratified split, tf.data pipeline
│   └── models.py                # baseline CNN + MobileNetV2 builders
├── train.py                    # CLI training entry point
├── evaluate.py                 # CLI evaluation entry point
└── requirements.txt
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset

Place the dataset so that it matches the structure above:
`data/raw/Unified_Dataset/<fruit>/<fresh|rotten>/*.jpg`.

## Reproducing the results

**1. Train the baseline CNN (Phase 2):**

```bash
python train.py --model baseline
```

**2. Train MobileNetV2 via transfer learning (Phase 3):**

```bash
python train.py --model mobilenet
```

Each run saves:
- `models/<name>.keras` — the trained model
- `reports/<name>_history.csv` — per-epoch loss/accuracy
- `reports/<name>_results.csv` — test-set accuracy/precision/recall/F1/model size

**3. Systematic hyperparameter tuning (Phase 3):**

```bash
python run_experiments.py --model baseline
python run_experiments.py --model mobilenet
```

Runs a fixed grid (2 optimizers × 2 learning rates × 2 batch sizes, 6 configs)
for a short number of epochs each, and logs every run to
`reports/hyperparameter_search.csv` — accuracy/precision/recall/F1, model
size, and inference latency per config. Once you've picked a winning config,
retrain it properly with the full epoch budget via `train.py` directly:

```bash
python train.py --model mobilenet --optimizer rmsprop --learning-rate 0.0001 --batch-size 32
```

`train.py` also now accepts `--optimizer {adam,rmsprop,sgd}` and
`--run-name <tag>` directly, so you can run one-off configs without going
through the full sweep.

**4. Evaluate a saved model (diagnostics, Phase 4):**

```bash
python evaluate.py --model-path models/baseline_cnn.keras --name baseline
python evaluate.py --model-path models/FreshLens_MobileNetV2.keras --name mobilenet
```

Each run saves:
- `reports/<name>_classification_report.txt`
- `reports/<name>_confusion_matrix.png`
- `reports/<name>_misclassified.png` — worst-performing / misclassified samples
- `reports/<name>_secondary_metrics.csv` — accuracy/precision/recall/F1 + inference latency (ms/image)

`evaluate.py` rebuilds the test split with the same seed and stratification
used in training, so it always evaluates on the same held-out 15% the model
never saw during training.

## Method Summary

| Stage | Details |
|---|---|
| Data | 13,121 images, 3 fruits × 2 quality classes = 6 classes, stratified 70/15/15 split |
| Augmentation | random flip, rotation, zoom, contrast (train split only) |
| Baseline | 3-block CNN (Conv-BN-Pool ×3) → GAP → Dense(128) → Dense(6, softmax) |
| Transfer learning | MobileNetV2 (ImageNet, frozen) → GAP → Dropout(0.3) → Dense(6, softmax) |
| Optimizer | Adam, lr = 1e-3, `ReduceLROnPlateau` (factor 0.2) + `EarlyStopping` (patience 5) |
| Explainability | Grad-CAM on the MobileNetV2 backbone (see notebook) |

## Notes on differences from the original notebook

- `preprocess_input` is now actually applied to the tensor fed into MobileNetV2
  (in the notebook it was computed but not used — the backbone received the
  same `/255`-scaled input as the baseline model instead of the `[-1, 1]`
  scaling `preprocess_input` provides).
- Model file size (`Model Size (MB)`) is computed automatically from the saved
  `.keras` file instead of via undefined `baseline_size` / `mobilenet_size`
  variables, which the notebook references in its comparison table but never
  defines.
- Classification report / confusion matrix labels now always use the fixed
  `LABEL_MAP` order. In the notebook, the baseline used `label_map.keys()`
  while the MobileNetV2 section used `sorted(test_df["label"].unique())` —
  those two orderings don't match, so the MobileNetV2 classification report
  and confusion matrix had mislabeled class names (the numbers were right,
  the tick/row labels weren't).