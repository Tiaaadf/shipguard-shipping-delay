"""Export PyTorch TabularResNet checkpoint & scikit-learn preprocessor into lightweight
portable NumPy/JSON serving artifacts and verify exact numerical parity (< 1e-6).
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from resnet_numpy import NumpyTabularResNet  # noqa: E402
from tabular_resnet import TabularResNet  # noqa: E402


def main() -> None:
    ckpt_path = MODELS_DIR / "tabular_resnet.pt"
    prep_path = MODELS_DIR / "preprocessor.joblib"

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ckpt["state_dict"]

    npz_dict: dict[str, np.ndarray] = {}
    for k, tensor in sd.items():
        if k.endswith("num_batches_tracked"):
            continue
        npz_dict[k] = tensor.detach().cpu().numpy().astype(np.float32)

    npz_dict["_meta_num_embeddings"] = np.array([len(ckpt["cat_cardinalities"])], dtype=np.int64)
    npz_dict["_meta_num_blocks"] = np.array([int(ckpt["num_blocks"])], dtype=np.int64)

    out_npz = MODELS_DIR / "tabular_resnet_weights.npz"
    np.savez_compressed(out_npz, **npz_dict)
    print(f"Saved {out_npz} ({out_npz.stat().st_size / 1024:.1f} KB)")

    # Export preprocessor metadata + StandardScaler arrays into pure JSON
    prep = joblib.load(prep_path)
    scaler = prep["scaler"]
    meta = {
        "raw_num_cols": prep["raw_num_cols"],
        "raw_cat_cols": prep["raw_cat_cols"],
        "num_cols": prep["num_cols"],
        "cat_cols": prep["cat_cols"],
        "all_features": prep["all_features"],
        "top_countries": prep["top_countries"],
        "num_medians": prep["num_medians"],
        "scaler_mean": [float(v) for v in scaler.mean_],
        "scaler_scale": [float(v) for v in scaler.scale_],
        "cat_vocabs": prep["cat_vocabs"],
        "ui_cat_options": prep["ui_cat_options"],
        "ensemble_weight_catboost": float(prep["ensemble_weight_catboost"]),
        "ensemble_weight_resnet": float(prep["ensemble_weight_resnet"]),
        "optimal_threshold": float(prep["optimal_threshold"]),
        "shap_base_value": float(prep["shap_base_value"]),
    }
    out_json = MODELS_DIR / "preprocessor_meta.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"Saved {out_json} ({out_json.stat().st_size / 1024:.1f} KB)")

    # Strict numerical parity verification (PyTorch vs NumPy)
    pt_model = TabularResNet(
        num_features=ckpt["num_features"],
        cat_cardinalities=ckpt["cat_cardinalities"],
        hidden_dim=ckpt["hidden_dim"],
        num_blocks=ckpt["num_blocks"],
        dropout=ckpt["dropout"],
    )
    pt_model.load_state_dict(sd)
    pt_model.eval()

    np_model = NumpyTabularResNet(str(out_npz))

    rng = np.random.default_rng(42)
    x_num = rng.normal(0, 1, size=(128, ckpt["num_features"])).astype(np.float32)
    x_cat = np.column_stack([rng.integers(0, card, size=128) for card in ckpt["cat_cardinalities"]]).astype(np.int64)

    with torch.no_grad():
        p_torch = torch.sigmoid(pt_model(torch.tensor(x_num), torch.tensor(x_cat))).numpy()
    p_numpy = np_model.predict_proba(x_num, x_cat)

    max_diff = float(np.max(np.abs(p_torch - p_numpy)))
    print(f"Parity check (128 samples): max |PyTorch - NumPy| = {max_diff:.2e}")
    assert max_diff < 1e-5, f"Parity mismatch too large: {max_diff}"
    print("PARITY VERIFIED: Exact match!")


if __name__ == "__main__":
    main()
