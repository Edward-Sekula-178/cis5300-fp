"""Representation similarity (Linear CKA) and frozen linear probe retention."""

from __future__ import annotations

from typing import Any

import numpy as np


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Compute exact Linear CKA between representation matrices X (N x D1) and Y (N x D2).

    CKA(X, Y) = ||Y_c^T X_c||_F^2 / (||X_c^T X_c||_F * ||Y_c^T Y_c||_F)
    Invariant to orthogonal transformations and isotropic scaling.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.ndim != 2 or y_arr.ndim != 2 or x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(f"Expected 2D matrices with equal rows, got {x_arr.shape} and {y_arr.shape}")

    xc = x_arr - x_arr.mean(axis=0, keepdims=True)
    yc = y_arr - y_arr.mean(axis=0, keepdims=True)

    cross = yc.T @ xc
    hsic_xy = float(np.sum(cross * cross))
    gram_x = xc.T @ xc
    gram_y = yc.T @ yc
    hsic_xx = float(np.sum(gram_x * gram_x))
    hsic_yy = float(np.sum(gram_y * gram_y))

    denom = float(np.sqrt(hsic_xx * hsic_yy))
    if denom <= 0.0:
        return 0.0
    return float(np.clip(hsic_xy / denom, 0.0, 1.0))


def cka_every_nth_layer(
    hidden_states_pi0: dict[int, np.ndarray],
    hidden_states_pi: dict[int, np.ndarray],
    stride: int = 4,
) -> tuple[float, dict[int, float]]:
    """Compute Linear CKA at every `stride`-th layer (default every 4th layer on 2,048 P2 tokens)."""
    layers = sorted(set(hidden_states_pi0.keys()) & set(hidden_states_pi.keys()))
    selected = [l for l in layers if l % stride == 0]
    per_layer = {l: linear_cka(hidden_states_pi0[l], hidden_states_pi[l]) for l in selected}
    mean_cka = float(np.mean(list(per_layer.values()))) if per_layer else float("nan")
    return mean_cka, per_layer


def train_and_eval_linear_probe(
    x_train_pi0: np.ndarray,
    y_train: np.ndarray,
    x_eval_pi0: np.ndarray,
    x_eval_pi: np.ndarray,
    y_eval: np.ndarray,
    max_iter: int = 500,
    seed: int = 0,
) -> dict[str, float]:
    """Train a linear probe on pi0 features and evaluate on pi features WITHOUT retraining.

    Used at the final checkpoint of each run for MMLU subject classification and SST-2 sentiment
    on both middle- and last-layer representations.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=max_iter, random_state=seed),
    )
    clf.fit(x_train_pi0, y_train)
    acc_pi0 = float(clf.score(x_eval_pi0, y_eval))
    acc_pi = float(clf.score(x_eval_pi, y_eval))
    retention = acc_pi / acc_pi0 if acc_pi0 > 0.0 else 0.0
    return {
        "probe_acc_pi0": acc_pi0,
        "probe_acc_pi": acc_pi,
        "probe_drop_abs": acc_pi0 - acc_pi,
        "probe_retention_ratio": retention,
    }


def extract_p2_hidden_states_torch(
    model: Any,
    token_ids: Any,
    layer_stride: int = 4,
    max_tokens: int = 2048,
    device: str = "cuda",
) -> dict[int, np.ndarray]:
    """Extract hidden states at every `layer_stride`-th layer across up to `max_tokens` P2 tokens."""
    import torch

    model.eval()
    collected: dict[int, list[np.ndarray]] = {}
    seen = 0
    with torch.no_grad():
        for seq in token_ids:
            if seen >= max_tokens:
                break
            inp = seq.to(device).unsqueeze(0) if seq.ndim == 1 else seq.to(device)
            out = model(input_ids=inp, output_hidden_states=True)
            hs = out.hidden_states  # tuple of (B, T, D)
            take = min(inp.shape[1], max_tokens - seen)
            for layer_idx in range(0, len(hs), layer_stride):
                arr = hs[layer_idx][0, :take, :].float().cpu().numpy()
                collected.setdefault(layer_idx, []).append(arr)
            seen += take
    return {k: np.concatenate(v, axis=0) for k, v in collected.items()}
