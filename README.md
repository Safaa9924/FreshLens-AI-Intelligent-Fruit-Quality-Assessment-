<div align="center">

![FreshLens AI](images/cover.jpg)

# 🍃 FreshLens AI: See Fresh. Sell Smart.

**Intelligent fruit quality assessment for smart retail using deep learning**

![Python](https://img.shields.io/badge/Python-3.x-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange) ![Model](https://img.shields.io/badge/Model-MobileNetV2-green) ![Accuracy](https://img.shields.io/badge/Test%20Accuracy-96.19%25-brightgreen) ![Size](https://img.shields.io/badge/Model%20Size-9.27%20MB-lightgrey)

[Problem](#-the-problem) · [Solution](#-the-solution) · [Dataset](#-dataset) · [Pipeline](#-data-pipeline) · [Models](#-modeling-approach) · [Results](#-results) · [Explainability](#-explainability) · [Deployment](#-deployment-vision)

</div>

---

## 📌 Overview

FreshLens AI classifies fruit as **fresh or rotten** from a single image, in real time, using a lightweight deep learning model (MobileNetV2). It is designed for the fruit supply chain, from farm collection points and wholesale markets to retail shelves, and replaces manual, inconsistent visual inspection with a fast and auditable AI decision.

**Highlights**

- 🍌🥭🍊 **6 classes:** Banana, Mango and Orange, each Fresh or Rotten
- 🎯 **96.19%** test accuracy, with a smaller and faster model than the baseline
- ⚡ **~11 ms** per image and a **9.27 MB** model, small enough for edge devices
- 🔍 **Grad-CAM** heatmaps show why an item was flagged

---

## 🎯 The Problem

Egypt wastes an estimated **18 million tonnes of food per year** (~155 kg per person), one of the highest rates in the world (UNEP Food Waste Index Report 2024). Fruits and vegetables are the worst-performing food category globally, with loss rates rising from 23.2% to 25.4% between 2015 and 2023 (FAO SDG 12.3.1). A large share of this loss happens *before* the product reaches a shelf, at the farm, in transport and at wholesale, where inspection is manual, slow and inconsistent.

![The problem](images/problem.jpg)

## 💡 The Solution

**Capture → AI Analysis (Computer Vision) → Quality Classification (Fresh / Rotten) → Business Action (Sell / Discount / Remove)**

The model returns a confidence-scored freshness verdict per item, which enables faster inspection, lower operating cost, less waste and better quality reaching the customer.

![Solution](images/solution.jpg)

### 👥 Who It's For

| Audience | Use |
|---|---|
| Retailers and supermarkets | Automate quality checks on incoming produce and shelf stock |
| Wholesale markets and packing houses | Catch spoilage earlier, where most loss occurs |
| Exporters | Generate objective, auditable quality records (e.g. Egypt's orange exports) |
| Policy and sustainability stakeholders | A measurable tool to support food-waste reduction |

### ✅ Business Value

![Business value](images/business-value.jpg)

| Benefit | Description |
|---|---|
| 🗑️ Reduce food waste | Detects rotten fruit early to prevent losses at every stage |
| ⚡ Faster inspection | Checks large volumes in seconds |
| 💰 Lower operating cost | Less manual effort and fewer sorting errors |
| ⭐ Better customer satisfaction | More consistent, higher-quality fruit |

---

## 🗺️ Project Workflow

![Project workflow](images/workflow.jpg)

---

## 🧠 What We Built

### 📂 Dataset

![Dataset](images/dataset.jpg)

- **13,121 images** across **3 fruit categories** × **2 quality classes** = **6 classes**
- Collected under varied lighting, camera angles, backgrounds, fruit sizes and spoilage patterns, which improves robustness
- Class distribution checked in EDA: the smallest class (Fresh Mango, 1,813 images) and the largest (Rotten Banana, 2,800) show no severe imbalance

<details>
<summary><b>See visual diversity and class distribution</b></summary>

![Visual diversity](images/diversity.jpg)

![Class distribution](images/class-distribution.jpg)

</details>

### 🔧 Data Pipeline

![Data preparation pipeline](images/data-pipeline.jpg)

`Raw Images → Label Encoding → Train/Val/Test Split (70/15/15) → RGB Conversion → Resize (224×224) → Normalization → Augmentation (train only) → Shuffle → Batch → Prefetch`

### 🤖 Modeling Approach

Two models were trained and compared.

**1. Baseline CNN (custom).** Conv2D + BatchNorm + MaxPooling blocks, GlobalAveragePooling, Dropout, Dense layers and a Softmax output.

![CNN architecture](images/cnn-architecture.jpg)

**2. MobileNetV2 (transfer learning).** Pretrained on ImageNet and fine-tuned for the 6-class task.

![MobileNet architecture](images/mobilenet-architecture.jpg)

**Why transfer learning?** Epoch time dropped from ~210 s to ~70 s, the model is light enough for edge devices, and it reaches higher accuracy from less data.

### ⚙️ Training Configuration

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 32 |
| Loss | Sparse Categorical Crossentropy |
| Callbacks | `EarlyStopping` (patience=5), `ReduceLROnPlateau` (factor=0.2) |

---

## 📊 Results

| Metric | Baseline CNN | **MobileNetV2 (final)** |
|---|---|---|
| Accuracy | 94.37% | **96.19%** |
| Precision | 94.28% | **96.22%** |
| Recall | 94.31% | **96.19%** |
| F1-score | 94.29% | **96.19%** |
| Inference time | 18.73 ms/image | **11.25 ms/image** |
| Model size | 20.14 MB | **9.27 MB** |

MobileNetV2 beats the baseline on every metric while being smaller and faster, which makes it the better choice for in-store deployment.

### Confusion matrix (test set, 1,969 images)

![Confusion matrix](images/confusion-matrix.jpg)

Of the 1,969 test images, **1,894 are classified correctly and 75 are not (3.81% error)**. The largest confusion is between **fresh and rotten orange** (23 images), followed by rotten mango predicted as fresh mango (8). Most remaining errors occur between visually similar fruit.

---

## 🔍 Explainability

![Grad-CAM](images/gradcam.jpg)

**Grad-CAM** highlights the regions that drove each prediction. Attention concentrates on bruised and discolored areas, so a manager can verify *why* an item was flagged as rotten.

---

## 🚀 Deployment Vision

At **~11 ms per image** and **9.27 MB**, the model is light enough for an edge device such as a shelf-mounted or conveyor camera.

`Supermarket Camera → AI Inspection (MobileNetV2) → Quality Classification → Inventory Optimization (restock / discount / remove)`

## 🔭 What's Next

- [ ] More fruit and vegetable categories
- [ ] Mobile app for store staff
- [ ] Real-time camera integration
- [ ] Full edge AI deployment in store

---

## 🛠️ Tech Stack

`Python` · `TensorFlow / Keras` · `MobileNetV2 (Transfer Learning)` · `CNN` · `Grad-CAM` · `NVIDIA GPU`

## 👩‍💻 Team

Haidy · Safaa · Samah · Shahinaz · Sally- samar

---

<div align="center"><i>"See Fresh. Sell Smart."</i></div>
