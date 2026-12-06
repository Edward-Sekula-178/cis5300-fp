"""Weight-space delta metrics: Frobenius, relative norm, spectral norm, stable rank, principal angles."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MatrixDeltaMetrics:
    name: str
    frobenius: float
    rel_frobenius: float
    spectral: float
    stable_rank: float
    principal_angle_mean_rad: float
    principal_angle_min_rad: float
    principal_angle_max_rad: float


def compute_matrix_delta_metrics(
    name: str,
    w0: np.ndarray,
    w: np.ndarray,
    top_k: int = 16,
) -> MatrixDeltaMetrics:
    """Compute exact matrix-level weight delta metrics for a 2D weight matrix.

    Metrics:
    - ||dW||_F
    - ||dW||_F / ||W_0||_F
    - spectral norm ||dW||_2 = sigma_1(dW)
    - stable rank = ||dW||_F^2 / ||dW||_2^2
    - principal angles between top-k left singular vectors of dW and W_0
    """
    w0_f = np.asarray(w0, dtype=np.float64)
    w_f = np.asarray(w, dtype=np.float64)
    if w0_f.ndim != 2 or w_f.ndim != 2 or w0_f.shape != w_f.shape:
        raise ValueError(f"Expected matching 2D matrices for {name}, got {w0_f.shape} vs {w_f.shape}")

    dw = w_f - w0_f
    frob = float(np.linalg.norm(dw, ord="fro"))
    w0_frob = float(np.linalg.norm(w0_f, ord="fro"))
    rel_frob = frob / w0_frob if w0_frob > 0.0 else 0.0

    if frob == 0.0:
        return MatrixDeltaMetrics(
            name=name,
            frobenius=0.0,
            rel_frobenius=0.0,
            spectral=0.0,
            stable_rank=0.0,
            principal_angle_mean_rad=0.0,
            principal_angle_min_rad=0.0,
            principal_angle_max_rad=0.0,
        )

    if max(w0_f.shape) > 512:
        from sklearn.utils.extmath import randomized_svd

        n_comp = min(top_k, min(w0_f.shape))
        u_dw, s_dw, _ = randomized_svd(
            dw.astype(np.float32, copy=False), n_components=n_comp, n_iter=4, random_state=0
        )
        u_w0, _, _ = randomized_svd(
            w0_f.astype(np.float32, copy=False), n_components=n_comp, n_iter=4, random_state=0
        )
    else:
        u_dw, s_dw, _ = np.linalg.svd(dw, full_matrices=False)
        u_w0, _, _ = np.linalg.svd(w0_f, full_matrices=False)
    spectral = float(s_dw[0])
    stable_rank = float((frob**2) / (spectral**2)) if spectral > 0.0 else 0.0

    k = min(top_k, u_dw.shape[1], u_w0.shape[1])
    cross = u_dw[:, :k].T @ u_w0[:, :k]
    cos_angles = np.linalg.svd(cross, compute_uv=False)
    cos_angles = np.clip(cos_angles, -1.0, 1.0)
    angles = np.arccos(cos_angles)

    return MatrixDeltaMetrics(
        name=name,
        frobenius=frob,
        rel_frobenius=rel_frob,
        spectral=spectral,
        stable_rank=stable_rank,
        principal_angle_mean_rad=float(np.mean(angles)),
        principal_angle_min_rad=float(np.min(angles)),
        principal_angle_max_rad=float(np.max(angles)),
    )


def reconstruct_lora_delta(lora_a: np.ndarray, lora_b: np.ndarray, alpha: float) -> np.ndarray:
    """Reconstruct exact dW = (alpha / rank) * B @ A for LoRA adapters."""
    a = np.asarray(lora_a, dtype=np.float64)
    b = np.asarray(lora_b, dtype=np.float64)
    rank = a.shape[0]
    return (float(alpha) / float(rank)) * (b @ a)


def summarize_weight_deltas(
    base_weights: Mapping[str, np.ndarray],
    ckpt_weights: Mapping[str, np.ndarray],
    top_k: int = 16,
) -> tuple[list[MatrixDeltaMetrics], dict[str, float]]:
    """Compute per-matrix and model-wide aggregated weight-space delta metrics."""
    per_matrix: list[MatrixDeltaMetrics] = []
    sq_dw_total = 0.0
    sq_w0_total = 0.0

    for name, w0 in base_weights.items():
        if name not in ckpt_weights:
            continue
        w0_arr = np.asarray(w0, dtype=np.float64)
        w_arr = np.asarray(ckpt_weights[name], dtype=np.float64)
        if w0_arr.ndim != 2:
            continue
        m = compute_matrix_delta_metrics(name, w0_arr, w_arr, top_k=top_k)
        per_matrix.append(m)
        sq_dw_total += m.frobenius**2
        sq_w0_total += float(np.sum(w0_arr**2))

    global_frob = float(np.sqrt(sq_dw_total))
    global_rel_frob = global_frob / float(np.sqrt(sq_w0_total)) if sq_w0_total > 0 else 0.0

    agg = {
        "weight_frobenius_global": global_frob,
        "weight_rel_frobenius_global": global_rel_frob,
        "weight_rel_frobenius_mean": float(np.mean([m.rel_frobenius for m in per_matrix])) if per_matrix else 0.0,
        "weight_spectral_mean": float(np.mean([m.spectral for m in per_matrix])) if per_matrix else 0.0,
        "weight_stable_rank_mean": float(np.mean([m.stable_rank for m in per_matrix])) if per_matrix else 0.0,
        "weight_principal_angle_mean_rad": (
            float(np.mean([m.principal_angle_mean_rad for m in per_matrix])) if per_matrix else 0.0
        ),
    }
    return per_matrix, agg
