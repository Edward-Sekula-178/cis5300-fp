"""Exact full-vocabulary fp32 KL divergence, answer-level KL/TV, entropy, and noise floor."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from kl_forgetting.utils.stats import SummaryStats, summarize_per_prompt


def _log_softmax_fp32(logits: np.ndarray) -> np.ndarray:
    """Numerically stable log-softmax strictly in fp32 (upcast from any input dtype)."""
    x = np.asarray(logits, dtype=np.float32)
    x_max = np.max(x, axis=-1, keepdims=True)
    shifted = x - x_max
    lse = np.log(np.sum(np.exp(shifted, dtype=np.float32), axis=-1, keepdims=True))
    return shifted - lse


def full_vocab_kl_and_entropy_np(
    logits_p: np.ndarray,
    logits_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact full-vocabulary KL(p || q), H(p), and H(q) at every token position in fp32.

    KL_t = sum_{v in V} p(v) [log p(v) - log q(v)]
    Never uses k1/k2/k3 estimators or bf16 log-prob differences.
    """
    log_p = _log_softmax_fp32(logits_p)
    log_q = _log_softmax_fp32(logits_q)
    p = np.exp(log_p, dtype=np.float32)
    q = np.exp(log_q, dtype=np.float32)

    kl = np.sum(p * (log_p - log_q), axis=-1, dtype=np.float64)
    kl = np.maximum(kl, 0.0)
    h_p = -np.sum(p * log_p, axis=-1, dtype=np.float64)
    h_q = -np.sum(q * log_q, axis=-1, dtype=np.float64)
    return kl, h_p, h_q


def full_vocab_kl_and_entropy_torch(logits_p: Any, logits_q: Any) -> tuple[Any, Any, Any]:
    """PyTorch GPU implementation enforcing strict fp32 logits and fp32 log-softmax."""
    import torch
    import torch.nn.functional as F

    lp_32 = logits_p.to(dtype=torch.float32)
    lq_32 = logits_q.to(device=lp_32.device, dtype=torch.float32)
    log_p = F.log_softmax(lp_32, dim=-1)
    log_q = F.log_softmax(lq_32, dim=-1)
    p = log_p.exp()
    q = log_q.exp()

    kl = torch.sum(p * (log_p - log_q), dim=-1).clamp_min(0.0)
    h_p = -torch.sum(p * log_p, dim=-1)
    h_q = -torch.sum(q * log_q, dim=-1)
    return kl, h_p, h_q


@dataclass(frozen=True)
class AnswerDivergenceResult:
    forward_kl: float  # KL(p_pi || p_pi0), add-alpha smoothed
    reverse_kl: float  # KL(p_pi0 || p_pi), add-alpha smoothed
    tv: float  # Total variation distance (unsmoothed)
    pinsker_bound: float  # sqrt(0.5 * forward_kl)
    support_size: int


def answer_level_kl_and_tv(
    answers_pi: list[str],
    answers_pi0: list[str],
    smoothing_alpha: float = 0.5,
) -> AnswerDivergenceResult:
    """Compute empirical answer-level KL (add-0.5 smoothing) and unsmoothed TV distance.

    Brief specification:
    - Draw 16 responses per prompt from each model
    - Extract final answer (move or option)
    - Compute KL with add-0.5 smoothing and exact TV with no smoothing.
    """
    if not answers_pi or not answers_pi0:
        raise ValueError("Both answers_pi and answers_pi0 must be non-empty.")

    c_pi = Counter(answers_pi)
    c_pi0 = Counter(answers_pi0)
    vocab = sorted(set(c_pi.keys()) | set(c_pi0.keys()))
    k = len(vocab)

    n_pi = float(len(answers_pi))
    n_pi0 = float(len(answers_pi0))

    # Unsmoothed empirical distributions for Total Variation
    p_raw = np.array([c_pi[a] / n_pi for a in vocab], dtype=np.float64)
    q_raw = np.array([c_pi0[a] / n_pi0 for a in vocab], dtype=np.float64)
    tv = 0.5 * float(np.sum(np.abs(p_raw - q_raw)))

    # Add-alpha smoothed distributions for KL
    p_sm = np.array([(c_pi[a] + smoothing_alpha) / (n_pi + smoothing_alpha * k) for a in vocab], dtype=np.float64)
    q_sm = np.array([(c_pi0[a] + smoothing_alpha) / (n_pi0 + smoothing_alpha * k) for a in vocab], dtype=np.float64)

    fwd_kl = max(0.0, float(np.sum(p_sm * (np.log(p_sm) - np.log(q_sm)))))
    rev_kl = max(0.0, float(np.sum(q_sm * (np.log(q_sm) - np.log(p_sm)))))
    pinsker = float(np.sqrt(0.5 * fwd_kl))

    return AnswerDivergenceResult(
        forward_kl=fwd_kl,
        reverse_kl=rev_kl,
        tv=tv,
        pinsker_bound=pinsker,
        support_size=k,
    )


def aggregate_per_prompt_kl(
    per_prompt_df: pd.DataFrame,
    value_col: str,
    noise_floor: float | None = None,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Aggregate sample-level KL into per-prompt means, then report summary stats + 3x noise flag."""
    by_prompt = per_prompt_df.groupby("prompt_id", sort=True)[value_col].mean().to_numpy(dtype=np.float64)
    stats: SummaryStats = summarize_per_prompt(by_prompt, n_resamples=n_resamples, seed=seed)
    below_floor = False
    if noise_floor is not None and np.isfinite(noise_floor):
        below_floor = stats.mean <= 3.0 * noise_floor
    return {
        "mean": stats.mean,
        "median": stats.median,
        "p90": stats.p90,
        "ci_low": stats.ci_low,
        "ci_high": stats.ci_high,
        "n_prompts": stats.n,
        "below_noise_floor_3x": below_floor,
    }


def compute_sequence_kl_records(
    checkpoint_id: str,
    probe: str,
    prompt_ids: list[str],
    sample_indices: list[int],
    token_kl_list: list[np.ndarray],
    token_entropy_pi_list: list[np.ndarray],
    token_entropy_pi0_list: list[np.ndarray],
    direction: str,
) -> pd.DataFrame:
    """Build per-prompt Parquet table keyed by checkpoint_id x probe x prompt_id x sample_index."""
    rows: list[dict[str, Any]] = []
    for pid, sidx, kl_toks, h_pi, h_pi0 in zip(
        prompt_ids, sample_indices, token_kl_list, token_entropy_pi_list, token_entropy_pi0_list
    ):
        kl_arr = np.asarray(kl_toks, dtype=np.float64)
        hp_arr = np.asarray(h_pi, dtype=np.float64)
        hq_arr = np.asarray(h_pi0, dtype=np.float64)
        n_tok = int(kl_arr.size)
        rows.append(
            {
                "checkpoint_id": checkpoint_id,
                "probe": probe,
                "direction": direction,
                "prompt_id": pid,
                "sample_index": int(sidx),
                "num_tokens": n_tok,
                "kl_sum": float(kl_arr.sum()) if n_tok > 0 else 0.0,
                "kl_per_token": float(kl_arr.mean()) if n_tok > 0 else 0.0,
                "entropy_pi": float(hp_arr.mean()) if n_tok > 0 else 0.0,
                "entropy_pi0": float(hq_arr.mean()) if n_tok > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def measure_noise_floor_torch(
    model_hf_id: str,
    input_ids_batches: list[Any],
    batch_size_a: int = 1,
    batch_size_b: int = 8,
    device: str = "cuda",
) -> float:
    """Measure numerical KL noise floor of pi0 against itself across batch sizes & attention kernels."""
    import gc

    import torch
    from transformers import AutoModelForCausalLM

    flat_seqs = [seq for batch in input_ids_batches for seq in batch]
    if not flat_seqs:
        return 0.0

    # Run eager pass and free VRAM completely before loading sdpa pass (halves peak GPU memory)
    logits_a = []
    model_eager = AutoModelForCausalLM.from_pretrained(
        model_hf_id, torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).to(device).eval()
    try:
        with torch.no_grad():
            for i in range(0, len(flat_seqs), batch_size_a):
                inp = torch.stack(flat_seqs[i : i + batch_size_a]).to(device)
                out = model_eager(input_ids=inp).logits.float().cpu()
                logits_a.extend(list(out))
    finally:
        del model_eager
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logits_b = []
    model_sdpa = AutoModelForCausalLM.from_pretrained(
        model_hf_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    try:
        with torch.no_grad():
            for i in range(0, len(flat_seqs), batch_size_b):
                inp = torch.stack(flat_seqs[i : i + batch_size_b]).to(device)
                out = model_sdpa(input_ids=inp).logits.float().cpu()
                logits_b.extend(list(out))
    finally:
        del model_sdpa
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    kls: list[float] = []
    for la, lb in zip(logits_a, logits_b):
        kl_t, _, _ = full_vocab_kl_and_entropy_torch(la, lb)
        kls.append(float(kl_t.mean().item()))

    del logits_a, logits_b
    gc.collect()
    return float(np.mean(kls)) if kls else 0.0
