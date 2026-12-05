"""Unit tests for weight deltas, LoRA reconstruction, diagonal Fisher, grad alignment, CKA, and probes."""

from __future__ import annotations

import numpy as np

from kl_forgetting.measurement.fisher import fisher_weighted_distance, gradient_alignment_cosine
from kl_forgetting.measurement.representations import linear_cka, train_and_eval_linear_probe
from kl_forgetting.measurement.weights import (
    compute_matrix_delta_metrics,
    reconstruct_lora_delta,
    summarize_weight_deltas,
)


def test_weight_delta_stable_rank_and_principal_angles() -> None:
    rng = np.random.default_rng(7)
    w0 = rng.normal(size=(32, 32))
    # Rank-1 update -> exact stable rank == 1.0
    u = rng.normal(size=(32, 1))
    v = rng.normal(size=(1, 32))
    dw = u @ v
    m = compute_matrix_delta_metrics("layer0", w0, w0 + dw, top_k=16)
    assert abs(m.stable_rank - 1.0) < 1e-6
    assert abs(m.frobenius - np.linalg.norm(dw, "fro")) < 1e-6

    # Orthogonal subspace update -> principal angles = pi/2
    w_a = np.zeros((16, 16))
    w_a[:4, :4] = np.eye(4)
    dw_orth = np.zeros((16, 16))
    dw_orth[4:8, 4:8] = np.eye(4)
    m_orth = compute_matrix_delta_metrics("orth", w_a, w_a + dw_orth, top_k=4)
    assert abs(m_orth.principal_angle_mean_rad - (np.pi / 2.0)) < 1e-6

    # LoRA reconstruction
    lora_a = rng.normal(size=(4, 16))
    lora_b = rng.normal(size=(16, 4))
    delta = reconstruct_lora_delta(lora_a, lora_b, alpha=8.0)
    assert np.allclose(delta, 2.0 * (lora_b @ lora_a))

    _, agg = summarize_weight_deltas({"w": w0}, {"w": w0 + dw})
    assert agg["weight_stable_rank_mean"] > 0.99


def test_fisher_distance_and_gradient_alignment() -> None:
    base = {"w": np.zeros(4), "b": np.zeros(2)}
    ckpt = {"w": np.array([1.0, 2.0, 0.0, 0.0]), "b": np.array([1.0, 1.0])}
    fisher = {"w": np.array([2.0, 0.5, 1.0, 1.0]), "b": np.array([4.0, 4.0])}
    # 0.5 * (2*1 + 0.5*4 + 4*1 + 4*1) = 0.5 * 12 = 6.0
    dist, _ = fisher_weighted_distance(base, ckpt, fisher)
    assert abs(dist - 6.0) < 1e-12

    cos_same, _ = gradient_alignment_cosine({"w": np.array([1.0, 2.0])}, {"w": np.array([2.0, 4.0])})
    assert abs(cos_same - 1.0) < 1e-12
    cos_opp, _ = gradient_alignment_cosine({"w": np.array([1.0, 0.0])}, {"w": np.array([-1.0, 0.0])})
    assert abs(cos_opp + 1.0) < 1e-12


def test_linear_cka_invariance_and_probe_retention() -> None:
    rng = np.random.default_rng(123)
    x = rng.normal(size=(128, 16))
    # Random orthogonal matrix Q
    q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    y_rot = 3.5 * (x @ q) + 10.0
    assert abs(linear_cka(x, y_rot) - 1.0) < 1e-9

    y_noise = rng.normal(size=(128, 16))
    assert linear_cka(x, y_noise) < 0.35

    # Linear probe retention without retraining
    y_lbl = (x[:, 0] > 0).astype(int)
    res = train_and_eval_linear_probe(
        x_train_pi0=x[:80],
        y_train=y_lbl[:80],
        x_eval_pi0=x[80:],
        x_eval_pi=x[80:] + 0.05 * rng.normal(size=(48, 16)),
        y_eval=y_lbl[80:],
    )
    assert res["probe_acc_pi0"] > 0.85
    assert res["probe_retention_ratio"] > 0.80
