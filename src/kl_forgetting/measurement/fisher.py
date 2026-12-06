"""Diagonal true Fisher-weighted distance (1/2 dtheta^T F dtheta) and step-0 gradient alignment."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def fisher_weighted_distance(
    base_params: Mapping[str, np.ndarray],
    ckpt_params: Mapping[str, np.ndarray],
    fisher_diag: Mapping[str, np.ndarray],
) -> tuple[float, dict[str, float]]:
    """Compute exact diagonal Fisher quadratic form: 0.5 * sum_i F_i * (theta_i - theta_{0,i})^2."""
    total = 0.0
    per_param: dict[str, float] = {}
    for name, f_vec in fisher_diag.items():
        if name not in base_params or name not in ckpt_params:
            continue
        delta = np.asarray(ckpt_params[name], dtype=np.float64) - np.asarray(base_params[name], dtype=np.float64)
        f_arr = np.asarray(f_vec, dtype=np.float64)
        contrib = 0.5 * float(np.sum(f_arr * (delta**2)))
        per_param[name] = contrib
        total += contrib
    return total, per_param


def gradient_alignment_cosine(
    grad_task: Mapping[str, np.ndarray],
    grad_eval: Mapping[str, np.ndarray],
) -> tuple[float, dict[str, float]]:
    """Compute per-layer and global cosine similarity between step-0 T1/T2 and P3 gradients."""
    per_layer: dict[str, float] = {}
    dot_total = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0

    for name in sorted(set(grad_task.keys()) & set(grad_eval.keys())):
        ga = np.asarray(grad_task[name], dtype=np.float64).ravel()
        gb = np.asarray(grad_eval[name], dtype=np.float64).ravel()
        dot = float(np.dot(ga, gb))
        na = float(np.linalg.norm(ga))
        nb = float(np.linalg.norm(gb))
        per_layer[name] = dot / (na * nb) if (na > 0.0 and nb > 0.0) else 0.0
        dot_total += dot
        norm_a_sq += na**2
        norm_b_sq += nb**2

    denom = float(np.sqrt(norm_a_sq) * np.sqrt(norm_b_sq))
    global_cos = dot_total / denom if denom > 0.0 else 0.0
    return global_cos, per_layer


def estimate_true_diagonal_fisher_torch(
    model: Any,
    sampled_sequences: list[tuple[Any, Any]],
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    """Estimate diagonal TRUE Fisher on pi_0 from 1,024 responses sampled from pi_0.

    Each element in `sampled_sequences` is (input_ids, response_mask) where tokens
    with response_mask == 1 were sampled directly from pi_0(y | x).
    """
    import torch
    import torch.nn.functional as F

    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # 8B params fit on an 80GB H100 (16.4GB weights + 16.4GB grad + 32.8GB fp32 accum = 65.6GB);
    # only offload accumulator to CPU for >10B models (e.g. 14B) to avoid 30x PCIe slowdown on S4.
    accum_device = "cpu" if total_params > 10_000_000_000 else device
    fisher_accum: dict[str, torch.Tensor] = {
        name: torch.zeros(p.shape, dtype=torch.float32, device=accum_device)
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    n_samples = len(sampled_sequences)
    if n_samples == 0:
        raise ValueError("sampled_sequences must be non-empty.")

    for input_ids, response_mask in sampled_sequences:
        model.zero_grad(set_to_none=True)
        inp = input_ids.to(device).unsqueeze(0) if input_ids.ndim == 1 else input_ids.to(device)
        mask = response_mask.to(device).unsqueeze(0) if response_mask.ndim == 1 else response_mask.to(device)
        logits = model(input_ids=inp).logits[:, :-1, :].float()
        targets = inp[:, 1:]
        tok_mask = mask[:, 1:].float()
        log_probs = F.log_softmax(logits, dim=-1)
        chosen_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        # Sum of log-probabilities over sampled response tokens (score function of sequence)
        seq_logp = (chosen_lp * tok_mask).sum()
        seq_logp.backward()

        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                g2 = p.grad.detach().float().pow_(2)
                p.grad = None
                if accum_device == "cpu":
                    fisher_accum[name].add_(g2.cpu())
                else:
                    fisher_accum[name].add_(g2)
                del g2

    return {name: (acc / float(n_samples)).cpu().numpy() for name, acc in fisher_accum.items()}
