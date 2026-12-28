import numpy as np


def _silu(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return x / (1.0 + np.exp(-x_clip))


def _bn1d(x: np.ndarray, w: dict[str, np.ndarray], prefix: str, eps: float = 1e-5) -> np.ndarray:
    mean = w[f"{prefix}.running_mean"]
    var = w[f"{prefix}.running_var"]
    gamma = w[f"{prefix}.weight"]
    beta = w[f"{prefix}.bias"]
    return ((x - mean) / np.sqrt(var + eps)) * gamma + beta


def _linear(x: np.ndarray, w: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    return x @ w[f"{prefix}.weight"].T + w[f"{prefix}.bias"]


class NumpyTabularResNet:
    """Zero-PyTorch NumPy inference runner executing exact trained TabularResNet weights."""

    def __init__(self, weights_npz_path: str) -> None:
        data = np.load(weights_npz_path)
        self.w: dict[str, np.ndarray] = {k: data[k].astype(np.float32) for k in data.files if not k.startswith("_meta_")}
        self.num_embeddings = int(data["_meta_num_embeddings"][0])
        self.num_blocks = int(data["_meta_num_blocks"][0])

    def predict_proba(self, x_num: np.ndarray, x_cat: np.ndarray) -> np.ndarray:
        x_num_f = np.asarray(x_num, dtype=np.float32)
        x_cat_i = np.asarray(x_cat, dtype=np.int64)

        embs = [self.w[f"embeddings.{i}.weight"][x_cat_i[:, i]] for i in range(self.num_embeddings)]
        x = np.concatenate([x_num_f] + embs, axis=1)

        # input_proj: Linear -> BatchNorm1d -> SiLU (Dropout is identity at eval)
        x = _linear(x, self.w, "input_proj.0")
        x = _bn1d(x, self.w, "input_proj.1")
        x = _silu(x)

        # Residual blocks: x + [BN -> SiLU -> Linear -> BN -> SiLU -> Dropout -> Linear]
        for b in range(self.num_blocks):
            h = _bn1d(x, self.w, f"blocks.{b}.block.0")
            h = _silu(h)
            h = _linear(h, self.w, f"blocks.{b}.block.2")
            h = _bn1d(h, self.w, f"blocks.{b}.block.3")
            h = _silu(h)
            h = _linear(h, self.w, f"blocks.{b}.block.6")
            x = x + h

        # head: BN -> SiLU -> Linear -> Sigmoid
        x = _bn1d(x, self.w, "head.0")
        x = _silu(x)
        logits = _linear(x, self.w, "head.2").squeeze(-1)
        logits_clip = np.clip(logits, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-logits_clip))
