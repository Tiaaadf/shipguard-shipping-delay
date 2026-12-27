import json
import random
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import torch
import torch.nn as nn
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from tabular_resnet import TabularResNet  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Strictly pre-shipment columns (ZERO post-shipment leakage!)
RAW_CAT_COLS = [
    "Shipping Mode",
    "Type",
    "Market",
    "Order Region",
    "Order Country",
    "Customer Segment",
    "Customer Country",
    "Department Name",
    "Category Name",
]

RAW_NUM_COLS = [
    "Days for shipment (scheduled)",
    "Order Item Quantity",
    "Order Item Product Price",
    "Order Item Discount Rate",
    "Sales",
    "Order Item Total",
    "Order Item Profit Ratio",
    "Latitude",
    "Longitude",
]

LEAKAGE_DROPPED = [
    "Days for shipping (real)",
    "Delivery Status",
    "shipping date (DateOrders)",
    "Order Status",
]


def engineer_features(df: pd.DataFrame, top_countries: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    dt = pd.to_datetime(out["order date (DateOrders)"], errors="coerce")
    out["order_hour"] = dt.dt.hour.fillna(12).astype(float)
    out["order_dayofweek"] = dt.dt.day_of_week.fillna(2).astype(float)
    out["order_month"] = dt.dt.month.fillna(6).astype(float)
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(float)
    out["is_rush_shipment"] = (out["Days for shipment (scheduled)"] <= 1).astype(float)
    out["discount_amount"] = (out["Sales"] - out["Order Item Total"]).clip(lower=0.0)
    out["mode_market"] = out["Shipping Mode"].astype(str) + "__" + out["Market"].astype(str)

    if top_countries is None:
        top_countries = out["Order Country"].value_counts().head(25).index.tolist()
    out["Order Country"] = out["Order Country"].where(out["Order Country"].isin(top_countries), "Other")
    return out, top_countries


def get_feature_lists() -> tuple[list[str], list[str]]:
    num_cols = RAW_NUM_COLS + [
        "order_hour",
        "order_dayofweek",
        "order_month",
        "is_weekend",
        "is_rush_shipment",
        "discount_amount",
    ]
    cat_cols = RAW_CAT_COLS + ["mode_market"]
    return num_cols, cat_cols


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    rep = classification_report(y_true, y_pred, target_names=["On-Time", "Late"], output_dict=True)
    cm = confusion_matrix(y_true, y_pred).tolist()

    correct_mask = y_pred == y_true
    conf = np.where(y_pred == 1, y_prob, 1.0 - y_prob)
    avg_conf_correct = float(conf[correct_mask].mean()) if correct_mask.any() else 0.0
    avg_conf_wrong = float(conf[~correct_mask].mean()) if (~correct_mask).any() else 0.0

    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred)), 4),
        "macro_f1": round(float(rep["macro avg"]["f1-score"]), 4),
        "weighted_f1": round(float(rep["weighted avg"]["f1-score"]), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": cm,
        "per_class": {
            "On-Time": {
                "precision": round(float(rep["On-Time"]["precision"]), 4),
                "recall": round(float(rep["On-Time"]["recall"]), 4),
                "f1": round(float(rep["On-Time"]["f1-score"]), 4),
                "support": int(rep["On-Time"]["support"]),
            },
            "Late": {
                "precision": round(float(rep["Late"]["precision"]), 4),
                "recall": round(float(rep["Late"]["recall"]), 4),
                "f1": round(float(rep["Late"]["f1-score"]), 4),
                "support": int(rep["Late"]["support"]),
            },
        },
        "confidence_analysis": {
            "correct_avg_conf": round(avg_conf_correct, 4),
            "incorrect_avg_conf": round(avg_conf_wrong, 4),
            "confidence_gap": round(avg_conf_correct - avg_conf_wrong, 4),
        },
    }


def train_tabular_resnet_config(
    X_tr_num, X_tr_cat, y_tr,
    X_va_num, X_va_cat, y_va,
    cat_cardinalities: list[int],
    hidden_dim: int,
    num_blocks: int,
    dropout: float,
    lr: float,
    epochs: int = 18,
    batch_size: int = 1024,
):
    torch.manual_seed(SEED)
    model = TabularResNet(
        num_features=X_tr_num.shape[1],
        cat_cardinalities=cat_cardinalities,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        dropout=dropout,
    )
    train_ds = TensorDataset(
        torch.tensor(X_tr_num, dtype=torch.float32),
        torch.tensor(X_tr_cat, dtype=torch.long),
        torch.tensor(y_tr, dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.tensor(X_va_num, dtype=torch.float32),
        torch.tensor(X_va_cat, dtype=torch.long),
        torch.tensor(y_va, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=2048, shuffle=False)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_auc": []}
    best_auc = -1.0
    best_state = None
    patience = 4
    no_improve = 0

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
        for bx_num, bx_cat, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx_num, bx_cat)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            tr_loss_sum += loss.item() * len(by)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            tr_correct += (preds == by).sum().item()
            tr_total += len(by)
        scheduler.step()

        model.eval()
        va_loss_sum = 0.0
        va_probs = []
        with torch.no_grad():
            for bx_num, bx_cat, by in val_loader:
                logits = model(bx_num, bx_cat)
                va_loss_sum += criterion(logits, by).item() * len(by)
                va_probs.append(torch.sigmoid(logits).numpy())
        va_probs = np.concatenate(va_probs)
        va_loss = va_loss_sum / len(y_va)
        va_acc = float(accuracy_score(y_va, (va_probs >= 0.5).astype(int)))
        va_auc = float(roc_auc_score(y_va, va_probs))

        history["train_loss"].append(round(tr_loss_sum / tr_total, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["train_acc"].append(round(tr_correct / tr_total, 4))
        history["val_acc"].append(round(va_acc, 4))
        history["val_auc"].append(round(va_auc, 4))

        if va_auc > best_auc + 1e-4:
            best_auc = va_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    elapsed = round(time.perf_counter() - t0, 1)
    model.load_state_dict(best_state)
    return model, history, best_auc, elapsed


def predict_resnet(model: TabularResNet, X_num: np.ndarray, X_cat: np.ndarray) -> np.ndarray:
    model.eval()
    ds = TensorDataset(torch.tensor(X_num, dtype=torch.float32), torch.tensor(X_cat, dtype=torch.long))
    loader = DataLoader(ds, batch_size=2048, shuffle=False)
    probs = []
    with torch.no_grad():
        for bx_num, bx_cat in loader:
            probs.append(torch.sigmoid(model(bx_num, bx_cat)).numpy())
    return np.concatenate(probs)


def save_plots(
    df_raw: pd.DataFrame,
    y_test: np.ndarray,
    probs_dict: dict[str, np.ndarray],
    metrics_summary: dict,
    resnet_hist: dict,
    shap_values: np.ndarray,
    X_shap_df: pd.DataFrame,
):
    sns.set_theme(style="whitegrid", font_scale=1.02)
    palette = ["#c026d3", "#e11d74", "#7c3aed", "#f59e0b"]

    # 1. EDA: Late Delivery Rate by Shipping Mode & Market
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    sm_rate = df_raw.groupby("Shipping Mode")["Late_delivery_risk"].mean().sort_values(ascending=False) * 100
    bars1 = axes[0].bar(sm_rate.index, sm_rate.values, color=["#be185d", "#db2777", "#9333ea", "#6366f1"])
    axes[0].set_title("Late Delivery Rate by Shipping Mode", fontweight="bold")
    axes[0].set_ylabel("Late Delivery Rate (%)")
    axes[0].set_ylim(0, 110)
    for b in bars1:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.1f}%", ha="center", fontweight="bold")

    mk_rate = df_raw.groupby("Market")["Late_delivery_risk"].mean().sort_values(ascending=False) * 100
    bars2 = axes[1].bar(mk_rate.index, mk_rate.values, color="#9333ea")
    axes[1].set_title("Late Delivery Rate by Market", fontweight="bold")
    axes[1].set_ylabel("Late Delivery Rate (%)")
    axes[1].set_ylim(0, 75)
    for b in bars2:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "eda_shipping_mode.png", dpi=150)
    plt.close()

    # 2. Model Comparison Bar Chart
    models = ["Tabular ResNet", "CatBoost (Tuned)", "Ensemble (Blended)"]
    keys = ["tabular_resnet", "catboost", "ensemble"]
    metric_names = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    metric_keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]

    x = np.arange(len(metric_names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (m_label, m_key) in enumerate(zip(models, keys)):
        vals = [metrics_summary[m_key][mk] * 100 for mk in metric_keys]
        rects = ax.bar(x + (i - 1) * w, vals, w, label=m_label, color=palette[i])
        for r in rects:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.6, f"{r.get_height():.1f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(50, 96)
    ax.set_title("Model Performance Comparison on Test Set (27,078 Orders)", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "model_comparison.png", dpi=150)
    plt.close()

    # 3. Confusion Matrices (3 side-by-side)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, (m_label, m_key) in zip(axes, zip(models, keys)):
        cm = np.array(metrics_summary[m_key]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="RdPu",
            cbar=False,
            xticklabels=["On-Time", "Late"],
            yticklabels=["On-Time", "Late"],
            ax=ax,
        )
        ax.set_title(f"{m_label}\nAcc: {metrics_summary[m_key]['accuracy']*100:.2f}% | F1: {metrics_summary[m_key]['f1_score']*100:.2f}%", fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "confusion_matrices.png", dpi=150)
    plt.close()

    # 4. ROC & Precision-Recall Curves
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for i, (m_label, m_key) in enumerate(zip(models, keys)):
        fpr, tpr, _ = roc_curve(y_test, probs_dict[m_key])
        auc_v = metrics_summary[m_key]["roc_auc"]
        axes[0].plot(fpr, tpr, label=f"{m_label} (AUC={auc_v:.4f})", color=palette[i], lw=2.2)

        prec, rec, _ = precision_recall_curve(y_test, probs_dict[m_key])
        pr_v = metrics_summary[m_key]["pr_auc"]
        axes[1].plot(rec, prec, label=f"{m_label} (PR-AUC={pr_v:.4f})", color=palette[i], lw=2.2)

    axes[0].plot([0, 1], [0, 1], "--", color="gray", alpha=0.6)
    axes[0].set_title("ROC Curve Comparison", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    axes[1].set_title("Precision-Recall Curve Comparison", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "roc_pr_curves.png", dpi=150)
    plt.close()

    # 5. Tabular ResNet Learning Curve
    ep_x = range(1, len(resnet_hist["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(ep_x, resnet_hist["train_loss"], label="Train Loss", color="#9333ea", lw=2)
    axes[0].plot(ep_x, resnet_hist["val_loss"], label="Val Loss", color="#e11d74", lw=2)
    axes[0].set_title("Tabular ResNet — Loss Curve", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend()

    axes[1].plot(ep_x, [v * 100 for v in resnet_hist["train_acc"]], label="Train Acc (%)", color="#9333ea", lw=2)
    axes[1].plot(ep_x, [v * 100 for v in resnet_hist["val_acc"]], label="Val Acc (%)", color="#e11d74", lw=2)
    axes[1].plot(ep_x, [v * 100 for v in resnet_hist["val_auc"]], "--", label="Val ROC-AUC (%)", color="#f59e0b", lw=2)
    axes[1].set_title("Tabular ResNet — Accuracy & AUC Curve", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score (%)")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "resnet_learning_curve.png", dpi=150)
    plt.close()

    # 6. Global SHAP Feature Importance Plot
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs_shap)[-12:]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.barh(
        [X_shap_df.columns[i] for i in order],
        mean_abs_shap[order],
        color="#be185d",
    )
    ax.set_title("Explainable AI (SHAP) — Top 12 Features Driving Delay Risk", fontweight="bold")
    ax.set_xlabel("Mean |SHAP Value| (Impact on Log-Odds)")
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "shap_summary.png", dpi=150)
    plt.close()


def main():
    csv_path = DATA_DIR / "DataCoSupplyChainDataset.csv"
    print(f"Loading {csv_path} ...")
    df_raw = pd.read_csv(csv_path, encoding="latin-1")
    print(f"Loaded shape: {df_raw.shape}")

    y = df_raw["Late_delivery_risk"].astype(int).values
    idx_all = np.arange(len(df_raw))
    idx_trainval, idx_test = train_test_split(idx_all, test_size=0.15, random_state=SEED, stratify=y)
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=0.15 / 0.85, random_state=SEED, stratify=y[idx_trainval]
    )

    # Fit feature engineering vocabulary ONLY on train split
    df_tr_eng, top_countries = engineer_features(df_raw.iloc[idx_train], top_countries=None)
    df_va_eng, _ = engineer_features(df_raw.iloc[idx_val], top_countries=top_countries)
    df_te_eng, _ = engineer_features(df_raw.iloc[idx_test], top_countries=top_countries)

    num_cols, cat_cols = get_feature_lists()
    all_features = num_cols + cat_cols
    print(f"Leakage-free pre-shipment features: {len(all_features)} ({len(num_cols)} num + {len(cat_cols)} cat)")

    # Save 25 real sample orders from test set for Batch CSV demo (strictly pre-shipment columns)
    sample_demo_cols = RAW_CAT_COLS + RAW_NUM_COLS + ["order date (DateOrders)"]
    df_raw.iloc[idx_test[:25]][sample_demo_cols].to_csv(DATA_DIR / "sample_batch_orders.csv", index=False)

    # Prepare numeric scaling & categorical vocab for Tabular ResNet
    num_medians = {c: float(df_tr_eng[c].median()) for c in num_cols}
    scaler = StandardScaler()
    X_tr_num = scaler.fit_transform(df_tr_eng[num_cols].fillna(num_medians).values.astype(np.float32))
    X_va_num = scaler.transform(df_va_eng[num_cols].fillna(num_medians).values.astype(np.float32))
    X_te_num = scaler.transform(df_te_eng[num_cols].fillna(num_medians).values.astype(np.float32))

    cat_vocabs = {}
    cat_cardinalities = []
    for c in cat_cols:
        uniq = sorted(df_tr_eng[c].fillna("Unknown").astype(str).unique().tolist())
        vocab = {"<UNK>": 0}
        for i, val in enumerate(uniq, start=1):
            vocab[val] = i
        cat_vocabs[c] = vocab
        cat_cardinalities.append(len(vocab))

    def encode_cats(df_part: pd.DataFrame) -> np.ndarray:
        arr = np.zeros((len(df_part), len(cat_cols)), dtype=np.int64)
        for j, c in enumerate(cat_cols):
            vocab = cat_vocabs[c]
            arr[:, j] = df_part[c].fillna("Unknown").astype(str).map(lambda v: vocab.get(v, 0)).values
        return arr

    X_tr_cat = encode_cats(df_tr_eng)
    X_va_cat = encode_cats(df_va_eng)
    X_te_cat = encode_cats(df_te_eng)

    y_tr, y_va, y_te = y[idx_train], y[idx_val], y[idx_test]

    # ==================== MODEL 1: TABULAR RESNET (HYPERPARAMETER TUNING) ====================
    print("\n=== Tuning Model 1: Tabular ResNet (PyTorch) ===")
    resnet_configs = [
        {"name": "ResNet-Small (h=128, b=2, do=0.20)", "hidden_dim": 128, "num_blocks": 2, "dropout": 0.20, "lr": 1.2e-3},
        {"name": "ResNet-Deep (h=256, b=3, do=0.25)", "hidden_dim": 256, "num_blocks": 3, "dropout": 0.25, "lr": 1.0e-3},
    ]
    resnet_trials = []
    best_resnet = None
    best_resnet_cfg = None
    best_resnet_hist = None
    best_resnet_auc = -1.0

    for cfg in resnet_configs:
        m, hist, va_auc, sec = train_tabular_resnet_config(
            X_tr_num, X_tr_cat, y_tr,
            X_va_num, X_va_cat, y_va,
            cat_cardinalities=cat_cardinalities,
            hidden_dim=cfg["hidden_dim"],
            num_blocks=cfg["num_blocks"],
            dropout=cfg["dropout"],
            lr=cfg["lr"],
        )
        va_probs = predict_resnet(m, X_va_num, X_va_cat)
        va_acc = float(accuracy_score(y_va, (va_probs >= 0.5).astype(int)))
        va_f1 = float(f1_score(y_va, (va_probs >= 0.5).astype(int)))
        n_params = sum(p.numel() for p in m.parameters())
        print(f"  {cfg['name']} -> Val Acc: {va_acc:.4f} | Val F1: {va_f1:.4f} | Val AUC: {va_auc:.4f} ({sec}s, {n_params:,} params)")
        resnet_trials.append({
            "config": cfg["name"],
            "hidden_dim": cfg["hidden_dim"],
            "num_blocks": cfg["num_blocks"],
            "dropout": cfg["dropout"],
            "lr": cfg["lr"],
            "params": int(n_params),
            "val_accuracy": round(va_acc, 4),
            "val_f1": round(va_f1, 4),
            "val_auc": round(va_auc, 4),
            "train_seconds": sec,
        })
        if va_auc > best_resnet_auc:
            best_resnet_auc = va_auc
            best_resnet = m
            best_resnet_cfg = cfg
            best_resnet_hist = hist

    va_prob_resnet = predict_resnet(best_resnet, X_va_num, X_va_cat)
    te_prob_resnet = predict_resnet(best_resnet, X_te_num, X_te_cat)

    # ==================== MODEL 2: CATBOOST (HYPERPARAMETER TUNING) ====================
    print("\n=== Tuning Model 2: CatBoost (Native Categoricals) ===")
    def prep_cb(df_part: pd.DataFrame) -> pd.DataFrame:
        d = df_part[all_features].copy()
        for c in num_cols:
            d[c] = d[c].fillna(num_medians[c]).astype(float)
        for c in cat_cols:
            d[c] = d[c].fillna("Unknown").astype(str)
        return d

    X_tr_cb = prep_cb(df_tr_eng)
    X_va_cb = prep_cb(df_va_eng)
    X_te_cb = prep_cb(df_te_eng)

    tr_pool = Pool(X_tr_cb, y_tr, cat_features=cat_cols)
    va_pool = Pool(X_va_cb, y_va, cat_features=cat_cols)
    te_pool = Pool(X_te_cb, y_te, cat_features=cat_cols)

    cb_configs = [
        {"name": "CatBoost-Base (d=6, lr=0.08, l2=3)", "depth": 6, "learning_rate": 0.08, "l2_leaf_reg": 3.0, "iterations": 500},
        {"name": "CatBoost-Deep (d=7, lr=0.07, l2=5)", "depth": 7, "learning_rate": 0.07, "l2_leaf_reg": 5.0, "iterations": 600},
        {"name": "CatBoost-Reg (d=6, lr=0.05, l2=8)", "depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 8.0, "iterations": 650},
    ]
    cb_trials = []
    best_cb = None
    best_cb_cfg = None
    best_cb_auc = -1.0

    for cfg in cb_configs:
        t0 = time.perf_counter()
        cb = CatBoostClassifier(
            iterations=cfg["iterations"],
            depth=cfg["depth"],
            learning_rate=cfg["learning_rate"],
            l2_leaf_reg=cfg["l2_leaf_reg"],
            max_ctr_complexity=2,
            eval_metric="AUC",
            random_seed=SEED,
            thread_count=-1,
            verbose=False,
        )
        cb.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=50, use_best_model=True)
        sec = round(time.perf_counter() - t0, 1)
        va_probs = cb.predict_proba(va_pool)[:, 1]
        va_acc = float(accuracy_score(y_va, (va_probs >= 0.5).astype(int)))
        va_f1 = float(f1_score(y_va, (va_probs >= 0.5).astype(int)))
        va_auc = float(roc_auc_score(y_va, va_probs))
        print(f"  {cfg['name']} -> Val Acc: {va_acc:.4f} | Val F1: {va_f1:.4f} | Val AUC: {va_auc:.4f} (best_iter={cb.get_best_iteration()}, {sec}s)")
        cb_trials.append({
            "config": cfg["name"],
            "depth": cfg["depth"],
            "learning_rate": cfg["learning_rate"],
            "l2_leaf_reg": cfg["l2_leaf_reg"],
            "best_iteration": int(cb.get_best_iteration()),
            "val_accuracy": round(va_acc, 4),
            "val_f1": round(va_f1, 4),
            "val_auc": round(va_auc, 4),
            "train_seconds": sec,
        })
        if va_auc > best_cb_auc:
            best_cb_auc = va_auc
            best_cb = cb
            best_cb_cfg = cfg

    va_prob_cb = best_cb.predict_proba(va_pool)[:, 1]
    te_prob_cb = best_cb.predict_proba(te_pool)[:, 1]

    # ==================== ENSEMBLE BLENDING & THRESHOLD OPTIMIZATION ====================
    print("\n=== Optimizing Weighted Ensemble & Classification Threshold on Validation Set ===")
    best_w = 0.7
    best_ens_auc = -1.0
    for w in np.linspace(0.0, 1.0, 41):
        p = w * va_prob_cb + (1.0 - w) * va_prob_resnet
        auc_v = roc_auc_score(y_va, p)
        if auc_v > best_ens_auc:
            best_ens_auc = auc_v
            best_w = float(w)

    va_prob_ens = best_w * va_prob_cb + (1.0 - best_w) * va_prob_resnet
    te_prob_ens = best_w * te_prob_cb + (1.0 - best_w) * te_prob_resnet

    # Find best F1 threshold on validation set while checking accuracy
    best_thr = 0.5
    best_thr_score = -1.0
    for thr in np.linspace(0.35, 0.65, 61):
        y_va_pred = (va_prob_ens >= thr).astype(int)
        # Combined balanced score: prioritize high Accuracy + F1
        score = 0.5 * accuracy_score(y_va, y_va_pred) + 0.5 * f1_score(y_va, y_va_pred)
        if score > best_thr_score:
            best_thr_score = score
            best_thr = float(thr)

    print(f"Best Ensemble Weight (CatBoost): {best_w:.2f} | ResNet: {1-best_w:.2f} | Val AUC: {best_ens_auc:.4f}")
    print(f"Optimal Decision Threshold: {best_thr:.3f}")

    # ==================== FINAL TEST EVALUATION ====================
    metrics_resnet = evaluate_predictions(y_te, te_prob_resnet, threshold=0.5)
    metrics_cb = evaluate_predictions(y_te, te_prob_cb, threshold=0.5)
    metrics_ens = evaluate_predictions(y_te, te_prob_ens, threshold=best_thr)

    print("\n=== FINAL TEST SET RESULTS (27,078 Orders) ===")
    for name, m in [("Tabular ResNet", metrics_resnet), ("CatBoost (Tuned)", metrics_cb), ("Ensemble (Blended)", metrics_ens)]:
        print(
            f"  {name:20s} | Acc: {m['accuracy']*100:.2f}% | Prec: {m['precision']*100:.2f}% | "
            f"Rec: {m['recall']*100:.2f}% | F1: {m['f1_score']*100:.2f}% | ROC-AUC: {m['roc_auc']:.4f}"
        )

    # Error analysis by Shipping Mode on Test Set
    te_sm = df_te_eng["Shipping Mode"].values
    te_pred_ens = (te_prob_ens >= best_thr).astype(int)
    by_mode = {}
    for sm in sorted(df_raw["Shipping Mode"].unique()):
        mask = te_sm == sm
        by_mode[sm] = {
            "count": int(mask.sum()),
            "actual_late_rate": round(float(y_te[mask].mean()), 4),
            "predicted_late_rate": round(float(te_pred_ens[mask].mean()), 4),
            "accuracy": round(float(accuracy_score(y_te[mask], te_pred_ens[mask])), 4),
            "f1_score": round(float(f1_score(y_te[mask], te_pred_ens[mask], zero_division=0)), 4),
        }

    # ==================== GLOBAL SHAP ANALYSIS ====================
    print("\n=== Computing Global SHAP Values (2,000 Stratified Test Samples) ===")
    shap_idx, _ = train_test_split(np.arange(len(X_te_cb)), train_size=2000, random_state=SEED, stratify=y_te)
    X_shap_df = X_te_cb.iloc[shap_idx].reset_index(drop=True)
    shap_pool = Pool(X_shap_df, cat_features=cat_cols)
    # CatBoost built-in exact TreeSHAP (fast, native categorical support!)
    shap_full = best_cb.get_feature_importance(shap_pool, type="ShapValues")
    shap_vals = shap_full[:, :-1]
    base_val = float(shap_full[0, -1])

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    global_shap = sorted(
        [
            {"feature": col, "mean_abs_shap": round(float(val), 4)}
            for col, val in zip(all_features, mean_abs_shap)
        ],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )
    print("Top 6 SHAP Features:", global_shap[:6])

    # ==================== SAVE MODELS & ARTIFACTS ====================
    print("\n=== Saving Models, Preprocessor, Metrics & Plots ===")
    best_cb.save_model(str(MODELS_DIR / "catboost_shipguard.cbm"))

    torch.save(
        {
            "state_dict": best_resnet.state_dict(),
            "num_features": X_tr_num.shape[1],
            "cat_cardinalities": cat_cardinalities,
            "hidden_dim": best_resnet_cfg["hidden_dim"],
            "num_blocks": best_resnet_cfg["num_blocks"],
            "dropout": best_resnet_cfg["dropout"],
        },
        MODELS_DIR / "tabular_resnet.pt",
    )

    # Dropdown options for UI (clean & sorted)
    ui_cat_options = {}
    for c in RAW_CAT_COLS:
        if c == "Order Country":
            ui_cat_options[c] = sorted(top_countries) + ["Other"]
        else:
            ui_cat_options[c] = sorted(df_raw[c].dropna().astype(str).unique().tolist())

    preprocessor = {
        "raw_num_cols": RAW_NUM_COLS,
        "raw_cat_cols": RAW_CAT_COLS,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "all_features": all_features,
        "top_countries": top_countries,
        "num_medians": num_medians,
        "scaler": scaler,
        "cat_vocabs": cat_vocabs,
        "ui_cat_options": ui_cat_options,
        "ensemble_weight_catboost": round(best_w, 4),
        "ensemble_weight_resnet": round(1.0 - best_w, 4),
        "optimal_threshold": round(best_thr, 4),
        "shap_base_value": round(base_val, 4),
    }
    joblib.dump(preprocessor, MODELS_DIR / "preprocessor.joblib")

    metrics_payload = {
        "dataset": {
            "name": "DataCo Smart Supply Chain for Big Data Analysis",
            "source_url": "https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis",
            "total_rows": int(len(df_raw)),
            "raw_columns": int(df_raw.shape[1]),
            "selected_features": int(len(all_features)),
            "train_rows": int(len(idx_train)),
            "val_rows": int(len(idx_val)),
            "test_rows": int(len(idx_test)),
            "class_distribution": {
                "On-Time (0)": int((y == 0).sum()),
                "Late (1)": int((y == 1).sum()),
            },
            "leakage_columns_dropped": LEAKAGE_DROPPED,
            "late_rate_by_shipping_mode": {
                sm: round(float(df_raw[df_raw["Shipping Mode"] == sm]["Late_delivery_risk"].mean()), 4)
                for sm in sorted(df_raw["Shipping Mode"].unique())
            },
        },
        "models": {
            "tabular_resnet": {
                "name": "Tabular ResNet (PyTorch)",
                "best_config": best_resnet_cfg,
                "params": int(sum(p.numel() for p in best_resnet.parameters())),
                "test_metrics": metrics_resnet,
                "history": best_resnet_hist,
                "tuning_trials": resnet_trials,
            },
            "catboost": {
                "name": "CatBoost Classifier (Tuned)",
                "best_config": best_cb_cfg,
                "best_iteration": int(best_cb.get_best_iteration()),
                "test_metrics": metrics_cb,
                "tuning_trials": cb_trials,
            },
            "ensemble": {
                "name": "Weighted Blending Ensemble (CatBoost + Tabular ResNet)",
                "weight_catboost": round(best_w, 4),
                "weight_resnet": round(1.0 - best_w, 4),
                "optimal_threshold": round(best_thr, 4),
                "test_metrics": metrics_ens,
            },
        },
        "error_analysis_by_shipping_mode": by_mode,
        "global_shap_top12": global_shap[:12],
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    save_plots(
        df_raw=df_raw,
        y_test=y_te,
        probs_dict={
            "tabular_resnet": te_prob_resnet,
            "catboost": te_prob_cb,
            "ensemble": te_prob_ens,
        },
        metrics_summary={
            "tabular_resnet": metrics_resnet,
            "catboost": metrics_cb,
            "ensemble": metrics_ens,
        },
        resnet_hist=best_resnet_hist,
        shap_values=shap_vals,
        X_shap_df=X_shap_df,
    )
    print("\nAll ShipGuard models, metrics, and evaluation plots saved successfully!")


if __name__ == "__main__":
    main()
