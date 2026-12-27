import io
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, Pool

from tabular_resnet import TabularResNet

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"

FEATURE_LABELS = {
    "Shipping Mode": "Shipping Mode",
    "Days for shipment (scheduled)": "Scheduled Ship Days",
    "mode_market": "Shipping Mode × Market",
    "is_rush_shipment": "Rush SLA (≤ 1 Day)",
    "Type": "Payment Type",
    "Market": "Target Market",
    "Order Region": "Order Region",
    "Order Country": "Order Country",
    "Customer Segment": "Customer Segment",
    "Customer Country": "Origin Country",
    "Department Name": "Department",
    "Category Name": "Product Category",
    "Order Item Quantity": "Item Quantity",
    "Order Item Product Price": "Unit Price ($)",
    "Order Item Discount Rate": "Discount Rate",
    "Sales": "Gross Sales ($)",
    "Order Item Total": "Net Order Total ($)",
    "Order Item Profit Ratio": "Profit Ratio",
    "Latitude": "Origin Latitude",
    "Longitude": "Origin Longitude",
    "order_hour": "Order Hour (0–23)",
    "order_dayofweek": "Order Day of Week",
    "order_month": "Order Month",
    "is_weekend": "Weekend Order",
    "discount_amount": "Discount Amount ($)",
}


FEATURE_LABELS_ID = {
    "Shipping Mode": "Moda Pengiriman",
    "Days for shipment (scheduled)": "Jadwal Kirim (Hari)",
    "mode_market": "Moda × Pasar",
    "is_rush_shipment": "SLA Kilat (≤ 1 Hari)",
    "Type": "Metode Pembayaran",
    "Market": "Pasar Tujuan",
    "Order Region": "Wilayah Pesanan",
    "Order Country": "Negara Tujuan",
    "Customer Segment": "Segmen Pelanggan",
    "Customer Country": "Negara Asal",
    "Department Name": "Departemen",
    "Category Name": "Kategori Produk",
    "Order Item Quantity": "Jumlah Barang",
    "Order Item Product Price": "Harga Satuan ($)",
    "Order Item Discount Rate": "Rasio Diskon",
    "Sales": "Penjualan Kotor ($)",
    "Order Item Total": "Total Bersih ($)",
    "Order Item Profit Ratio": "Rasio Profit",
    "Latitude": "Lintang Asal",
    "Longitude": "Bujur Asal",
    "order_hour": "Jam Pesan (0–23)",
    "order_dayofweek": "Hari Pemesanan",
    "order_month": "Bulan Pemesanan",
    "is_weekend": "Order Akhir Pekan",
    "discount_amount": "Nilai Diskon ($)",
}


def _risk_tier(prob: float, lang: str = "en") -> tuple[str, str]:
    is_id = lang == "id"
    if prob >= 0.70:
        return ("Risiko Tinggi" if is_id else "High Risk"), "high"
    if prob >= 0.45:
        return ("Risiko Sedang" if is_id else "Moderate Risk"), "medium"
    return ("Risiko Rendah" if is_id else "Low Risk"), "low"


def _build_recommendations(row: dict[str, Any], prob: float, top_shap: list[dict[str, Any]], lang: str = "en") -> list[str]:
    recs: list[str] = []
    mode = str(row.get("Shipping Mode", ""))
    sched = float(row.get("Days for shipment (scheduled)", 4))
    is_id = lang == "id"

    if prob >= 0.70:
        recs.append(
            "Prioritaskan pesanan ini di antrean packing dan dispatch gudang untuk mencegah pelanggaran SLA."
            if is_id
            else "Prioritize this order in warehouse packing and dispatch queues to prevent an SLA breach."
        )
    elif prob >= 0.45:
        recs.append(
            "Pantau progres manifest kurir secara berkala dan siapkan notifikasi pengiriman proaktif ke pelanggan."
            if is_id
            else "Monitor carrier manifest milestones closely and prepare proactive customer delivery updates."
        )
    else:
        recs.append(
            "Jendela pengiriman berada di zona aman; proses melalui alur pemenuhan standar."
            if is_id
            else "Delivery window is within a safe margin; process through standard fulfillment."
        )

    if mode == "First Class" or sched <= 1:
        recs.append(
            "First Class memiliki tingkat keterlambatan historis tertinggi (95,3% di DataCo) karena buffer SLA hanya 1 hari — pertimbangkan perpanjangan estimasi atau kurir ekspres khusus."
            if is_id
            else "First Class carries the highest historical delay rate (95.3% in DataCo) due to a tight 1-day SLA buffer — consider extending the promised window or assigning a dedicated express carrier."
        )
    elif mode == "Second Class":
        recs.append(
            "Second Class memiliki risiko keterlambatan historis tinggi (76,6%); percepat serah-terima ke ekspedisi dalam 12 jam setelah pesanan masuk."
            if is_id
            else "Second Class shows an elevated historical delay rate (76.6%); expedite carrier handoff within 12 hours of order placement."
        )

    top_pos = [s for s in top_shap if s["shap_value"] > 0.05]
    if top_pos:
        drivers = ", ".join(s["label"] for s in top_pos[:2])
        recs.append(
            f"Faktor pendorong risiko terbesar pada pesanan ini: {drivers}."
            if is_id
            else f"Top delay risk drivers for this order: {drivers}."
        )
    return recs


class ShipGuardService:
    def __init__(self) -> None:
        self._prep: dict[str, Any] | None = None
        self._cb: CatBoostClassifier | None = None
        self._resnet: TabularResNet | None = None
        self._metrics: dict[str, Any] | None = None

    def _ensure_loaded(self) -> None:
        if self._prep is None:
            self._prep = joblib.load(MODELS_DIR / "preprocessor.joblib")
        if self._cb is None:
            cb = CatBoostClassifier()
            cb.load_model(str(MODELS_DIR / "catboost_shipguard.cbm"))
            self._cb = cb
        if self._resnet is None:
            ckpt = torch.load(MODELS_DIR / "tabular_resnet.pt", map_location="cpu", weights_only=True)
            model = TabularResNet(
                num_features=ckpt["num_features"],
                cat_cardinalities=ckpt["cat_cardinalities"],
                hidden_dim=ckpt["hidden_dim"],
                num_blocks=ckpt["num_blocks"],
                dropout=ckpt["dropout"],
            )
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self._resnet = model

    def get_metrics(self) -> dict[str, Any]:
        if self._metrics is None:
            path = MODELS_DIR / "metrics.json"
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    self._metrics = json.load(f)
            else:
                self._metrics = {}
        return self._metrics

    def get_ui_schema(self) -> dict[str, Any]:
        self._ensure_loaded()
        return {
            "cat_options": self._prep["ui_cat_options"],
            "ensemble_weight_catboost": self._prep["ensemble_weight_catboost"],
            "ensemble_weight_resnet": self._prep["ensemble_weight_resnet"],
            "optimal_threshold": self._prep["optimal_threshold"],
        }

    def _prepare_dataframe(self, df_in: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        self._ensure_loaded()
        p = self._prep
        df = df_in.copy()

        def _num_series(col_name: str, default_val: float) -> pd.Series:
            if col_name in df.columns:
                return pd.to_numeric(df[col_name], errors="coerce").fillna(default_val).astype(float)
            return pd.Series(default_val, index=df.index, dtype=float)

        def _str_series(col_name: str, default_val: str = "Unknown") -> pd.Series:
            if col_name in df.columns:
                return df[col_name].fillna(default_val).astype(str)
            return pd.Series(default_val, index=df.index, dtype=str)

        # Numeric defaults & derived fields
        qty = _num_series("Order Item Quantity", 1.0)
        price = _num_series("Order Item Product Price", 120.0)
        disc_rate = _num_series("Order Item Discount Rate", 0.05)

        if "Sales" not in df.columns or df["Sales"].isna().all():
            df["Sales"] = price * qty
        else:
            df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce").fillna(price * qty)

        if "Order Item Total" not in df.columns or df["Order Item Total"].isna().all():
            df["Order Item Total"] = df["Sales"] * (1.0 - disc_rate)
        else:
            df["Order Item Total"] = pd.to_numeric(df["Order Item Total"], errors="coerce").fillna(
                df["Sales"] * (1.0 - disc_rate)
            )

        df["Order Item Quantity"] = qty
        df["Order Item Product Price"] = price
        df["Order Item Discount Rate"] = disc_rate

        if "order date (DateOrders)" in df.columns:
            dt = pd.to_datetime(df["order date (DateOrders)"], errors="coerce")
            df["order_hour"] = dt.dt.hour.fillna(12).astype(float)
            df["order_dayofweek"] = dt.dt.day_of_week.fillna(2).astype(float)
            df["order_month"] = dt.dt.month.fillna(6).astype(float)
        else:
            df["order_hour"] = _num_series("order_hour", 14.0)
            df["order_dayofweek"] = _num_series("order_dayofweek", 2.0)
            df["order_month"] = _num_series("order_month", 6.0)

        df["Shipping Mode"] = _str_series("Shipping Mode", "Standard Class")
        df["Market"] = _str_series("Market", "Europe")
        df["Order Country"] = _str_series("Order Country", "Other")

        # Map scheduled days cleanly from Shipping Mode if omitted
        mode_sched_map = {"Same Day": 0.0, "First Class": 1.0, "Second Class": 2.0, "Standard Class": 4.0}
        if "Days for shipment (scheduled)" not in df.columns:
            df["Days for shipment (scheduled)"] = df["Shipping Mode"].map(mode_sched_map).fillna(4.0)
        else:
            df["Days for shipment (scheduled)"] = pd.to_numeric(
                df["Days for shipment (scheduled)"], errors="coerce"
            ).fillna(df["Shipping Mode"].map(mode_sched_map).fillna(4.0))

        df["is_weekend"] = (df["order_dayofweek"] >= 5).astype(float)
        df["is_rush_shipment"] = (df["Days for shipment (scheduled)"] <= 1).astype(float)
        df["discount_amount"] = (df["Sales"] - df["Order Item Total"]).clip(lower=0.0)
        df["mode_market"] = df["Shipping Mode"].astype(str) + "__" + df["Market"].astype(str)

        top_countries = set(p["top_countries"])
        df["Order Country"] = df["Order Country"].astype(str).where(df["Order Country"].astype(str).isin(top_countries), "Other")

        for col in p["num_cols"]:
            if col not in df.columns:
                df[col] = p["num_medians"][col]
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(p["num_medians"][col]).astype(float)

        for col in p["cat_cols"]:
            if col not in df.columns:
                df[col] = "Unknown"
            df[col] = df[col].fillna("Unknown").astype(str)

        df_cb = df[p["all_features"]].copy()
        X_num = p["scaler"].transform(df[p["num_cols"]].values.astype(np.float32))
        X_cat = np.zeros((len(df), len(p["cat_cols"])), dtype=np.int64)
        for j, col in enumerate(p["cat_cols"]):
            vocab = p["cat_vocabs"][col]
            X_cat[:, j] = df[col].map(lambda v: vocab.get(v, 0)).values

        return df_cb, X_num, X_cat

    def predict_single(self, payload: dict[str, Any], model_choice: str = "ensemble", lang: str = "en") -> dict[str, Any]:
        t0 = time.perf_counter()
        self._ensure_loaded()
        p = self._prep
        lang = "id" if str(lang).lower().strip() == "id" else "en"
        is_id = lang == "id"

        df_in = pd.DataFrame([payload])
        df_cb, X_num, X_cat = self._prepare_dataframe(df_in)

        pool = Pool(df_cb, cat_features=p["cat_cols"])
        prob_cb = float(self._cb.predict_proba(pool)[0, 1])

        with torch.no_grad():
            logits = self._resnet(
                torch.tensor(X_num, dtype=torch.float32),
                torch.tensor(X_cat, dtype=torch.long),
            )
            prob_resnet = float(torch.sigmoid(logits)[0].item())

        w_cb = float(p["ensemble_weight_catboost"])
        prob_ens = w_cb * prob_cb + (1.0 - w_cb) * prob_resnet

        choice = model_choice.lower().strip()
        if choice == "catboost":
            active_prob = prob_cb
            active_name = "CatBoost Classifier (Tuned)"
            thr = 0.5
        elif choice == "resnet":
            active_prob = prob_resnet
            active_name = "Tabular ResNet (PyTorch)"
            thr = 0.5
        else:
            active_prob = prob_ens
            active_name = "Weighted Ensemble (CatBoost + Tabular ResNet)"
            thr = float(p["optimal_threshold"])

        is_late = bool(active_prob >= thr)
        tier_label, tier_key = _risk_tier(active_prob, lang=lang)
        label_map = FEATURE_LABELS_ID if is_id else FEATURE_LABELS

        # Real-time exact TreeSHAP from CatBoost
        shap_row = self._cb.get_feature_importance(pool, type="ShapValues")[0]
        shap_vals = shap_row[:-1]
        base_val = float(shap_row[-1])

        shap_items = []
        for feat, sv in zip(p["all_features"], shap_vals):
            raw_val = df_cb.iloc[0][feat]
            if isinstance(raw_val, (float, np.floating)):
                disp_val = f"{raw_val:.2f}" if abs(raw_val) < 1000 else f"{raw_val:,.0f}"
            else:
                disp_val = str(raw_val)
            shap_items.append(
                {
                    "feature": feat,
                    "label": label_map.get(feat, feat),
                    "value": disp_val,
                    "shap_value": round(float(sv), 4),
                    "direction": "late" if sv >= 0 else "ontime",
                }
            )
        shap_items.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        top_shap = shap_items[:10]

        recs = _build_recommendations(df_cb.iloc[0].to_dict(), active_prob, top_shap, lang=lang)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        pred_text = (
            ("Berisiko Terlambat" if is_late else "Pengiriman Tepat Waktu")
            if is_id
            else ("Late Delivery Risk" if is_late else "On-Time Delivery")
        )

        return {
            "active_model": active_name,
            "prediction": pred_text,
            "is_late": is_late,
            "delay_probability": round(active_prob, 4),
            "ontime_probability": round(1.0 - active_prob, 4),
            "threshold": round(thr, 3),
            "risk_tier": tier_label,
            "risk_key": tier_key,
            "model_comparison": {
                "catboost": round(prob_cb, 4),
                "tabular_resnet": round(prob_resnet, 4),
                "ensemble": round(prob_ens, 4),
            },
            "shap": {
                "base_value": round(base_val, 4),
                "top_features": top_shap,
            },
            "recommendations": recs,
            "latency_ms": latency_ms,
        }

    def predict_batch(self, csv_bytes: bytes, model_choice: str = "ensemble", lang: str = "en") -> dict[str, Any]:
        t0 = time.perf_counter()
        self._ensure_loaded()
        p = self._prep
        lang = "id" if str(lang).lower().strip() == "id" else "en"
        is_id = lang == "id"

        try:
            df_raw = pd.read_csv(io.BytesIO(csv_bytes), encoding="utf-8")
        except UnicodeDecodeError:
            df_raw = pd.read_csv(io.BytesIO(csv_bytes), encoding="latin-1")

        if len(df_raw) == 0:
            raise ValueError("File CSV kosong." if is_id else "Uploaded CSV file is empty.")
        if len(df_raw) > 5000:
            df_raw = df_raw.head(5000).copy()

        df_cb, X_num, X_cat = self._prepare_dataframe(df_raw)
        pool = Pool(df_cb, cat_features=p["cat_cols"])
        prob_cb = self._cb.predict_proba(pool)[:, 1]

        with torch.no_grad():
            logits = self._resnet(
                torch.tensor(X_num, dtype=torch.float32),
                torch.tensor(X_cat, dtype=torch.long),
            )
            prob_resnet = torch.sigmoid(logits).numpy()

        w_cb = float(p["ensemble_weight_catboost"])
        prob_ens = w_cb * prob_cb + (1.0 - w_cb) * prob_resnet

        choice = model_choice.lower().strip()
        if choice == "catboost":
            probs = prob_cb
            thr = 0.5
        elif choice == "resnet":
            probs = prob_resnet
            thr = 0.5
        else:
            probs = prob_ens
            thr = float(p["optimal_threshold"])

        preds = (probs >= thr).astype(int)
        tiers = [_risk_tier(float(pr), lang=lang)[0] for pr in probs]
        tier_keys = [_risk_tier(float(pr), lang="en")[1] for pr in probs]
        late_lbl = "Berisiko Telat" if is_id else "Late Risk"
        ontime_lbl = "Tepat Waktu" if is_id else "On-Time"

        out_df = pd.DataFrame(
            {
                "Shipping Mode": df_cb["Shipping Mode"],
                "Market": df_cb["Market"],
                "Order Country": df_cb["Order Country"],
                "Category": df_cb["Category Name"],
                "Scheduled Days": df_cb["Days for shipment (scheduled)"].astype(int),
                "Sales ($)": df_cb["Sales"].round(2),
                "Delay Prob (%)": (probs * 100).round(2),
                "Prediction": np.where(preds == 1, late_lbl, ontime_lbl),
                "Risk Tier": tiers,
                "_is_late": preds.astype(int),
                "_tier_key": tier_keys,
            }
        )

        by_mode = (
            out_df.groupby("Shipping Mode")["_is_late"]
            .apply(lambda s: round(float(s.mean() * 100), 1))
            .to_dict()
        )

        csv_out = out_df.drop(columns=["_is_late", "_tier_key"]).to_csv(index=False)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "total_orders": int(len(out_df)),
            "late_count": int(preds.sum()),
            "ontime_count": int((preds == 0).sum()),
            "late_rate_pct": round(float(preds.mean() * 100), 2),
            "high_risk_count": int((probs >= 0.70).sum()),
            "avg_delay_prob_pct": round(float(probs.mean() * 100), 2),
            "late_rate_by_mode": by_mode,
            "rows": out_df.head(100).to_dict(orient="records"),
            "csv_download": csv_out,
            "latency_ms": latency_ms,
        }


service = ShipGuardService()
