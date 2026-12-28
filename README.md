# ShipGuard — Logistics Shipping Delay Risk Prediction

### Web-Based Pre-Shipment Delay Risk Prediction Using Tabular ResNet and CatBoost with Explainable AI (SHAP)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-PythonAnywhere-b8256a)](https://tiaaadf.pythonanywhere.com)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Tabular%20ResNet-ee4c2c.svg)](https://pytorch.org/)
[![CatBoost](https://img.shields.io/badge/CatBoost-Tuned%20GBDT-ffcc00.svg)](https://catboost.ai/)
[![Flask](https://img.shields.io/badge/Flask-Custom%20Web%20API-000000.svg)](https://flask.palletsprojects.com/)
[![SHAP](https://img.shields.io/badge/XAI-TreeSHAP-9b5de5.svg)](https://shap.readthedocs.io/)

<div align="center">
  <img src="https://img.shields.io/badge/Best%20ROC--AUC-0.8188-brightgreen" alt="Best ROC-AUC">
  <img src="https://img.shields.io/badge/Best%20PR--AUC-0.8665-brightgreen" alt="Best PR-AUC">
  <img src="https://img.shields.io/badge/Best%20F1--Score-75.51%25-purple" alt="Best F1">
  <img src="https://img.shields.io/badge/Dataset-180%2C519%20Orders-blue" alt="Dataset Size">
</div>

---

## Table of Contents
- [1. Project Description](#1-project-description)
- [2. Dataset & Data Leakage Audit](#2-dataset--data-leakage-audit)
- [3. Installation Steps](#3-installation-steps)
- [4. Model Description](#4-model-description)
- [5. Results and Analysis](#5-results-and-analysis)
- [6. Live Demo Link & Web Features](#6-live-demo-link--web-features)
- [7. Project Structure](#7-project-structure)

---

## 1. Project Description

### Background & Problem Statement
Late deliveries are one of the largest drivers of customer churn, SLA penalties, and operational cost in modern supply-chain transportation. Most shipment tracking systems only detect delays *after* a parcel is already late in transit. **ShipGuard** solves this problem **before dispatch** by predicting the probability of a shipping delay (`Late_delivery_risk`) strictly from pre-shipment order attributes (shipping mode, scheduled SLA window, target market/region, payment type, order timing, and item economics).

### Objectives
- Build and rigorously compare **two distinct modern tabular architectures**: a PyTorch deep learning model (**Tabular ResNet** with entity embeddings) and a gradient boosting model (**CatBoost** with native categorical handling).
- Enforce a **strict leakage-free pipeline** by auditing and removing all post-shipment columns (`Days for shipping (real)`, `Delivery Status`, `shipping date`, `Order Status`).
- Improve generalization through **pre-shipment feature engineering**, **hyperparameter tuning**, **weighted probability blending ensemble**, and **validation threshold optimization**.
- Deploy a responsive **Custom Web Application (Flask + HTML/CSS/JS + Chart.js)** featuring **real-time Explainable AI (SHAP)**, automated operational mitigation advice, and **batch CSV scanning**.

### Academic Context
- **Course:** Machine Learning (Semester 7) — Module Final Exam (UAP)
- **Domain:** Transportation & Logistics (`Tabular Data`)
- **Institution:** Informatics Laboratory, University of Muhammadiyah Malang (UMM)

---

## 2. Dataset & Data Leakage Audit

### Dataset Source
- **Dataset:** [DataCo Smart Supply Chain for Big Data Analysis (Kaggle)](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis)
- **Total Records:** **180,519 rows × 53 raw columns** *(100% of the dataset used directly without downsampling or synthetic augmentation)*
- **Split Strategy:** Stratified `70% Train (126,363)` / `15% Validation (27,078)` / `15% Test (27,078)`, `SEED = 42`

### Target Class Distribution (`Late_delivery_risk`)
| Class | Label | Total Orders | Proportion |
| :--- | :---: | :---: | :---: |
| **On-Time / Early** | `0` | 81,542 | 45.17% |
| **Late Delivery** | `1` | 98,977 | 54.83% |
| **Total** | — | **180,519** | **100.00%** |

### Data Leakage Audit & Feature Engineering
To ensure realistic pre-shipment predictions, the following **post-shipment leakage columns** were explicitly dropped before splitting and modeling:
- `Days for shipping (real)` — directly reveals actual transit days after delivery.
- `Delivery Status` — directly contains `"Late delivery"` outcome strings.
- `shipping date (DateOrders)` — reveals real dispatch/shipping delta.
- `Order Status` — post-order resolution status (`CANCELED`/`SUSPECTED_FRAUD` deterministically zero out delivery risk).

From the remaining clean attributes, **25 pre-shipment features** (15 numerical + 10 categorical) were constructed, including engineered temporal and interaction features: `order_hour`, `order_dayofweek`, `order_month`, `is_weekend`, `is_rush_shipment` (`scheduled_days <= 1`), `discount_amount`, and `mode_market` (`Shipping Mode × Market`).

![EDA Late Delivery Rate by Shipping Mode and Market](assets/eda_shipping_mode.png)

> **Key EDA Insight:** `First Class` exhibits a **95.3% historical late delivery rate** (1-day scheduled buffer) and `Second Class` exhibits **76.6%**, whereas `Standard Class` (4-day buffer) drops to **38.1%**.

---

## 3. Installation Steps

### Prerequisites
- Python **3.11 – 3.12**
- [PDM](https://pdm-project.org/) (recommended) or `pip`

### Option A — Run Locally with PDM (Recommended)
```bash
git clone https://github.com/Tiaaadf/shipguard-shipping-delay.git
cd shipguard-shipping-delay
pdm install
pdm run start
```

### Option B — Run Locally with `pip`
```bash
git clone https://github.com/Tiaaadf/shipguard-shipping-delay.git
cd shipguard-shipping-delay
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python src/app.py
```

Open your browser at **`http://127.0.0.1:7860`**.

### Option C — Re-run Full Training, Tuning & SHAP Pipeline
Place `DataCoSupplyChainDataset.csv` inside `data/`, then run:
```bash
pdm run train
# or: python scripts/train_shipguard.py
```

---

## 4. Model Description

### Model 1 — Tabular ResNet (`PyTorch` Deep Learning)
A modern **pre-activated Deep Residual Network** tailored for heterogeneous tabular data, combining learned **Entity Embeddings** for all 10 categorical features with `StandardScaler`-normalized numerical inputs.

```text
Inputs: [15 Scaled Numerical Features] + [10 Categorical Entity Embeddings]
    ↓
Concatenate → Linear(in_dim → 256) → BatchNorm1d → SiLU → Dropout(0.125)
    ↓
3 × ResidualBlock:
    x + [BatchNorm1d → SiLU → Linear(256→256) → BatchNorm1d → SiLU → Dropout(0.25) → Linear(256→256)]
    ↓
BatchNorm1d → SiLU → Linear(256 → 1) → Sigmoid Probability
```
- **Best Tuned Configuration:** `hidden_dim=256`, `num_blocks=3`, `dropout=0.25`, `lr=1e-3`, `AdamW` (`weight_decay=1e-4`), `CosineAnnealingLR`, gradient clipping (`2.0`), **425,302 trainable parameters**.

### Model 2 — CatBoost Classifier (Tuned Gradient Boosted Oblivious Trees)
**CatBoost** builds symmetric (*oblivious*) decision trees with **native ordered target encoding** for high-cardinality categorical columns (`Order Country`, `Order Region`, `Category Name`, `mode_market`), avoiding one-hot sparsity and delivering millisecond-latency **exact TreeSHAP** explanations.
- **Best Tuned Configuration:** `depth=7`, `learning_rate=0.07`, `l2_leaf_reg=5.0`, `max_ctr_complexity=2`, `early_stopping_rounds=50`, converged at **596 trees**.

### Accuracy Improvement — Hyperparameter Tuning, Weighted Ensemble & Threshold Optimization
1. **Hyperparameter Tuning (Validation Set):**
   | Configuration | Val Accuracy | Val F1 | Val ROC-AUC | Train Time |
   | :--- | :---: | :---: | :---: | :---: |
   | `ResNet-Small (h=128, b=2, do=0.20)` | 71.31% | 69.64% | 0.7815 | 61.6s |
   | **`ResNet-Deep (h=256, b=3, do=0.25)`** | **71.39%** | **70.15%** | **0.7855** | 104.7s |
   | `CatBoost-Base (d=6, lr=0.08, l2=3)` | 71.90% | 69.75% | 0.7996 | 29.5s |
   | **`CatBoost-Deep (d=7, lr=0.07, l2=5)`** | **72.16%** | **70.13%** | **0.8100** | 38.8s |
   | `CatBoost-Reg (d=6, lr=0.05, l2=8)` | 71.69% | 69.33% | 0.7954 | 43.9s |

2. **Weighted Probability Blending & Threshold Tuning:**
   Optimized strictly on the validation set:
   $$P_{\text{ensemble}} = 0.90 \cdot P_{\text{CatBoost}} + 0.10 \cdot P_{\text{TabularResNet}}, \quad \tau^* = 0.410$$

---

## 5. Results and Analysis

### Overall Test Set Performance (27,078 Unseen Orders)

| Model | Accuracy | Precision | Recall | F1-Score | Macro-F1 | ROC-AUC | PR-AUC | Confidence Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tabular ResNet (PyTorch)** | 72.16% | 82.14% | 62.90% | 71.24% | 72.13% | 0.7925 | 0.8513 | +0.1152 |
| **CatBoost Classifier (Tuned)** | 73.00% | **85.66%** | 60.97% | 71.24% | **72.90%** | 0.8183 | 0.8658 | +0.1184 |
| **Weighted Ensemble ($\tau=0.41$)** | **73.15%** | 75.52% | **75.50%** | **75.51%** | **72.90%** | **0.8188** | **0.8665** | **+0.1401** |

![Model Performance Comparison](assets/model_comparison.png)

### Key Comparative Findings
1. **CatBoost vs Tabular ResNet:** CatBoost outperforms Tabular ResNet in ranking quality (`ROC-AUC 0.8183` vs `0.7925`) and precision (`85.66%` vs `82.14%`) because oblivious trees capture sharp conditional rules across categorical shipping modes, payment types, and order hours without smoothing out abrupt SLA thresholds.
2. **Impact of Ensemble + Threshold Optimization:** Combining both models and tuning $\tau^* = 0.410$ boosts **Recall from 60.97% → 75.50%** and **F1-Score by +4.27% (`71.24% → 75.51%`)**, while achieving the highest overall **Accuracy (`73.15%`)**, **ROC-AUC (`0.8188`)**, **PR-AUC (`0.8665`)**, and **Confidence Gap (`+0.1401` — correct avg conf `0.7386` vs incorrect `0.5985`)**.
3. **Why Leakage-Free Accuracy Is ~73.15% (Not 97%):** Removing `Days for shipping (real)` and `Delivery Status` prevents artificial 97%+ scores caused by post-hoc leakage. As shown in the breakdown below, high-urgency modes reach **95.65% – 97.77% accuracy**, while residual uncertainty concentrates in `Standard Class` (4-day window exposed to external transit variance).

### ROC, Precision-Recall, Confusion Matrices & Learning Curves

![ROC and Precision-Recall Curves](assets/roc_pr_curves.png)

![Confusion Matrices](assets/confusion_matrices.png)

![Tabular ResNet Learning Curve](assets/resnet_learning_curve.png)

### Error Analysis by Shipping Mode (Ensemble on Test Set)

| Shipping Mode | Test Orders | Actual Late Rate | Ensemble Accuracy | Ensemble F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Same Day** | 1,481 | 45.71% | **97.77%** | **97.62%** |
| **First Class** | 4,230 | 95.65% | **95.65%** | **97.78%** |
| **Second Class** | 5,294 | 77.01% | 77.05% | 87.03% |
| **Standard Class** | 16,073 | 37.62% | 63.67% | 45.21% |

### Explainable AI — Global SHAP Feature Importance

![Global SHAP Feature Importance](assets/shap_summary.png)

| Rank | Feature | Mean \|SHAP\| | Domain Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | `Shipping Mode` | 1.1561 | Primary driver — First & Second Class carry tight SLA buffers |
| 2 | `Type` (Payment) | 0.4316 | Payment verification flow directly affects dispatch clearance |
| 3 | `Days for shipment (scheduled)` | 0.3522 | Shorter promised transit windows elevate breach risk |
| 4 | `order_hour` *(engineered)* | 0.2506 | Late-day cutoffs critically drive Same Day & next-day delays |
| 5 | `is_rush_shipment` *(engineered)* | 0.2251 | Captures high-pressure ≤ 1-day SLA shipments |
| 6 | `mode_market` *(engineered)* | 0.0590 | Captures regional corridor congestion per shipping class |

---

## 6. Live Demo Link & Web Features

- **Live Demo (PythonAnywhere WSGI):** [https://tiaaadf.pythonanywhere.com](https://tiaaadf.pythonanywhere.com)
- **GitHub Repository:** [https://github.com/Tiaaadf/shipguard-shipping-delay](https://github.com/Tiaaadf/shipguard-shipping-delay)

### Web Application Features
1. **Overview Dashboard (Haze-Inspired Plum UI):** Executive control panel with Light & Dark Mode toggle, live **English (`EN`) / Bahasa Indonesia (`ID`)** language switcher, Ensemble ROC-AUC progression curve, circular Test Accuracy gauge, EDA delay-rate bar chart, and top global SHAP drivers.
2. **Single Order Risk Predictor & Live SHAP:** Interactive pre-shipment form with 3 quick scenario presets (`First Class`, `Second Class`, `Standard Class`), auto-synced SLA windows, live model switcher (`Ensemble` / `CatBoost` / `Tabular ResNet`), side-by-side 3-model probability comparison, **real-time diverging TreeSHAP chart**, and automated operational mitigation recommendations.
3. **Batch CSV Scanner:** Upload multi-order CSV files up to 5,000 rows (or test instantly with the included 25-order real test sample), visualize late-risk proportions per shipping mode, inspect scored rows, and export results as CSV.
4. **Model Analytics Dashboard:** Interactive Chart.js metric comparison, global SHAP bar chart, hyperparameter tuning logs, per-shipping-mode error analysis, and high-resolution evaluation plots.

---

## 7. Project Structure

```text
shipguard-shipping-delay/
├── assets/                          # Saved evaluation plots for README & web analytics
│   ├── eda_shipping_mode.png
│   ├── model_comparison.png
│   ├── confusion_matrices.png
│   ├── roc_pr_curves.png
│   ├── resnet_learning_curve.png
│   └── shap_summary.png
├── data/
│   └── sample_batch_orders.csv      # 25 real test orders for 1-click batch CSV demo
├── models/
│   ├── catboost_shipguard.cbm       # Tuned CatBoost model
│   ├── tabular_resnet.pt            # Tuned PyTorch Tabular ResNet checkpoint
│   ├── tabular_resnet_weights.npz   # Exported lightweight NumPy inference weights (parity < 1e-6)
│   ├── preprocessor.joblib          # Scaler, categorical vocabularies, optimal ensemble weights
│   ├── preprocessor_meta.json       # Portable JSON scaler & vocabulary metadata for serving
│   └── metrics.json                 # Complete verified evaluation & SHAP metrics
├── notebooks/
│   └── shipguard_experiments.ipynb  # Reproducible EDA, training & evaluation notebook
├── scripts/
│   ├── train_shipguard.py           # End-to-end local training, tuning, ensemble & SHAP script
│   └── export_lightweight_artifacts.py # Exports PyTorch/scaler artifacts for low-RAM cloud serving
├── src/
│   ├── app.py                       # Flask web server & REST API endpoints
│   ├── shipguard_service.py         # Model loading, leakage-free feature engineering & live SHAP
│   ├── tabular_resnet.py            # PyTorch ResidualBlock & TabularResNet architecture
│   ├── resnet_numpy.py              # Zero-PyTorch NumPy forward pass for cloud serving (~104 MB RAM)
│   ├── templates/index.html         # Responsive custom web UI (Light/Dark + EN/ID)
│   └── static/
│       ├── css/style.css            # Haze-inspired Plum Light & Dark dashboard theme
│       └── js/main.js               # jQuery, Chart.js, live i18n & async API calls
├── pyproject.toml                   # PDM configuration & scripts
├── pdm.lock                         # Locked dependencies
├── requirements.txt                 # Pip dependencies
└── README.md
```

---

## Author
- **Tia** — Machine Learning Semester 7, Informatics Engineering, University of Muhammadiyah Malang
