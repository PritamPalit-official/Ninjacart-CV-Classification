<div align="center">

# Ninjacart Fresh-Produce Computer Vision Classification

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.1-5C3EE8?logo=opencv&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-4%20passed-brightgreen)

End-to-end 4-class Computer Vision classification pipeline built on **3,486 Ninjacart scraped market & produce images** (`indian market`, `onion`, `potato`, `tomato`), progressing from an overfitting **Baseline CNN** to a **Regularized CNN**, and benchmarking **MobileNet**, **ResNet50**, and **VGG19** transfer learning architectures.


**Live Streamlit App:** [https://pritampalit-official-ninjacart-cv-classification-app-8z568t.streamlit.app/](https://pritampalit-official-ninjacart-cv-classification-app-8z568t.streamlit.app/)
</div>

---

## Table of Contents
- [1. Business Problem & Dataset Overview (Stage 1)](#1-business-problem--dataset-overview-stage-1)
- [2. Exploratory Analysis & Preprocessing (Stage 2)](#2-exploratory-analysis--preprocessing-stage-2)
- [3. Model Progression: Scratch CNNs vs. Transfer Learning (Stage 3)](#3-model-progression-scratch-cnns-vs-transfer-learning-stage-3)
- [4. Benchmark Comparison, Confusion Matrices & Recommendations (Stage 4)](#4-benchmark-comparison-confusion-matrices--recommendations-stage-4)
- [5. Project Structure & How to Run](#5-project-structure--how-to-run)

---

## 1. Business Problem & Dataset Overview (Stage 1)

**Ninjacart** automates India's fresh-produce supply chain by sorting produce from farms to retail businesses within 12 hours. An image classifier must accurately recognize core staples (**onion**, **potato**, **tomato**) while rejecting noisy cluttered web/market scenes (**indian market**).

| Split | `indian market` | `onion` | `potato` | `tomato` | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Train (`train/` → 80/20 Train/Val)** | 599 | 849 | 898 | 789 | **3,135** (`2,508` train / `627` val) |
| **Held-Out Test (`test/`)** | 81 | 83 | 81 | 106 | **351** |

---

## 2. Exploratory Analysis & Preprocessing (Stage 2)

- **Non-Uniform Dimensions & Mixed Modes:** Raw scraped images vary widely in aspect ratio and resolution (including palette `P` and grayscale `L` files inside `indian market` and `potato`). All images are safely converted to 3-channel **RGB**, uniformly squared to **`160 × 160 × 3`**, and rescaled by **`1/255`** to `[0.0, 1.0]`.
- **Stratified Split Integrity:** Training data is split **`80/20` stratified** (`2,508` train / `627` validation, `random_state=42`) while the **`351`-image test folder** remains completely unseen until final evaluation.

| Sample Images & Raw Dimensions | Train vs. Test Distribution | Dimension Spread Across Classes |
| :---: | :---: | :---: |
| ![Sample Grid](images/sample_grid.png) | ![Class Distribution](images/class_distribution.png) | ![Dimensions Distribution](images/image_dimensions_distribution.png) |

---

## 3. Model Progression: Scratch CNNs vs. Transfer Learning (Stage 3)

1. **Baseline CNN (`3 Conv-Pool blocks + Flatten + Dense 128`):** Reached **`97.25%`** train accuracy vs. **`80.38%`** validation (**`+16.87%`** overfit gap) and **`75.21%`** test accuracy.
2. **Regularized CNN (`RandomFlip/Rotation/Zoom` + `BatchNormalization` + `Dropout` + `GlobalAveragePooling2D` + `EarlyStopping`/`ModelCheckpoint`/`TensorBoard`):** Reduced parameters by `98.3%` (`6.65M` → `111k`), collapsed the overfitting gap to **`2.19%`**, and boosted held-out test accuracy by **`+11.40` pts** to **`86.61%`**.
3. **Transfer Learning (`VGG19`, `ResNet50`, `MobileNet`):** Initialized with **ImageNet** weights + custom classification head, trained frozen with `Adam(1e-3)` and fine-tuned across the top 15 layers at `Adam(1e-4)` using consistent **`EarlyStopping`**, **`ModelCheckpoint`**, and **`TensorBoard`** callbacks.

| Overfitting Fix (Baseline vs. Regularized CNN) | Transfer Learning Curves (VGG19 / ResNet50 / MobileNet) |
| :---: | :---: |
| ![Baseline vs Regularized Curves](images/baseline_vs_regularized_curves.png) | ![Transfer Learning Curves](images/transfer_learning_curves.png) |

---

## 4. Benchmark Comparison, Confusion Matrices & Recommendations (Stage 4)

### Held-Out Test Set (`351` Images) Benchmark

| Model | Parameters | Epochs Run | Train Acc | Val Acc | Test Acc | Overfit Gap | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline CNN** | 6,647,492 | 12 | 97.25% | 80.38% | 75.21% | 16.87% | 0.7392 |
| **Regularized CNN** | 111,460 | 18 | 89.91% | 87.72% | 86.61% | 2.19% | 0.8555 |
| **MobileNet (Transfer + FT)** | 3,364,676 | 13 | 98.72% | 96.17% | 90.60% | 2.55% | 0.9010 |
| **ResNet50 (Transfer + FT)** | 23,858,692 | 11 | 99.84% | **97.29%** | 92.02% | 2.55% | 0.9154 |
| **VGG19 (Transfer + FT)** | 20,092,612 | 12 | 97.33% | 95.53% | **94.30%** | **1.79%** | **0.9392** |

### Per-Class Test Performance — Best Model (`VGG19`, `n = 351`)

| Class | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| `indian market` | 0.9722 | 0.8642 | 0.9150 | 81 |
| `onion` | 0.9277 | 0.9277 | 0.9277 | 83 |
| `potato` | 0.8681 | 0.9753 | 0.9186 | 81 |
| `tomato` | **1.0000** | 0.9906 | **0.9953** | 106 |
| **Overall / Macro Avg** | **0.9420** | **0.9394** | **0.9392** | **351** |

| Benchmark Chart | Confusion Matrices (All 5 Models) | Unseen Test Predictions (VGG19) |
| :---: | :---: | :---: |
| ![Model Benchmark](images/model_benchmark_comparison.png) | ![Confusion Matrices](images/confusion_matrices_comparison.png) | ![Best Model Predictions](images/best_model_predictions.png) |

### Production Recommendation
- **Server / Collection-Center Gate (`VGG19`):** Recommended when accuracy is top priority (**`94.30%`** test accuracy, **`0.9392`** macro F1, minimal **`1.79%`** train-val gap), with remaining errors largely limited to visually dusty/brown onions vs. potatoes and busy stalls containing produce crates.
- **Field Agent / Edge Mobile App (`MobileNet`):** Recommended when on-device memory and latency dominate (**`90.60%`** test accuracy with **`3.36M`** parameters — **`~6×`** fewer parameters than `VGG19` and **`~7×`** fewer than `ResNet50`).

---

## 5. Project Structure & How to Run

```text
ninjacart-cv-classification/
├── data/                         # Place train/ and test/ subfolders here (excluded from git)
├── images/                       # 8 EDA, curve, confusion matrix, and prediction plots
├── logs/                         # TensorBoard training event logs (git-ignored)
├── models/                       # Best ModelCheckpoint .keras weights (git-ignored)
├── tests/test_ninjacart.py       # Pytest unit tests for data checks, CNN builders & callbacks
├── ninjacart_cv.py               # Modular Stages 1-4 CLI pipeline & benchmark runner
├── Ninjacart_CV_Classification.ipynb  # Annotated notebook covering all 4 Stages
├── results_summary.json          # Verified JSON outputs & confusion matrices
├── requirements.txt
└── pytest.ini
```

### Quickstart
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# Run unit tests
pytest -q

# Run full CV training & evaluation benchmark
python ninjacart_cv.py
```
