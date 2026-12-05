"""Unit tests for exact fp32 full-vocabulary KL, answer-level KL/TV, Pinsker bound, and noise floor."""

from __future__ import annotations

import numpy as np

from kl_forgetting.measurement.kl import (
    aggregate_per_prompt_kl,
    answer_level_kl_and_tv,
    compute_sequence_kl_records,
    full_vocab_kl_and_entropy_np,
)


def test_full_vocab_kl_analytic_and_fp32_precision() -> None:
    # Two-token analytic categorical distribution: p = [0.8, 0.2], q = [0.3, 0.7]
    p_probs = np.array([0.8, 0.2], dtype=np.float64)
    q_probs = np.array([0.3, 0.7], dtype=np.float64)
    logits_p = (np.log(p_probs)[None, :] + 100.0).astype(np.float32)  # shift invariance in fp32
    logits_q = (np.log(q_probs)[None, :] - 50.0).astype(np.float32)

    kl, hp, hq = full_vocab_kl_and_entropy_np(logits_p, logits_q)
    expected_kl = float(np.sum(p_probs * np.log(p_probs / q_probs)))
    expected_hp = float(-np.sum(p_probs * np.log(p_probs)))
    expected_hq = float(-np.sum(q_probs * np.log(q_probs)))

    assert abs(kl[0] - expected_kl) < 1e-5
    assert abs(hp[0] - expected_hp) < 1e-5
    assert abs(hq[0] - expected_hq) < 1e-5

    # Identical distributions have exact 0 KL
    kl_zero, _, _ = full_vocab_kl_and_entropy_np(logits_p, logits_p)
    assert kl_zero[0] < 1e-7


def test_answer_level_kl_tv_and_pinsker() -> None:
    ans_pi = ["A"] * 12 + ["B"] * 4
    ans_pi0 = ["A"] * 4 + ["B"] * 12
    res = answer_level_kl_and_tv(ans_pi, ans_pi0, smoothing_alpha=0.5)

    # Exact unsmoothed TV = 0.5 * (|0.75 - 0.25| + |0.25 - 0.75|) = 0.5
    assert abs(res.tv - 0.5) < 1e-12
    assert res.forward_kl > 0.0
    assert abs(res.forward_kl - res.reverse_kl) < 1e-12  # symmetric counts
    assert res.pinsker_bound == np.sqrt(0.5 * res.forward_kl)
    # Smoothed TV is strictly bounded by Pinsker bound of smoothed KL
    p_sm = np.array([12.5 / 17.0, 4.5 / 17.0])
    q_sm = np.array([4.5 / 17.0, 12.5 / 17.0])
    tv_sm = 0.5 * float(np.sum(np.abs(p_sm - q_sm)))
    assert tv_sm <= res.pinsker_bound + 1e-12


def test_per_prompt_aggregation_and_noise_floor_flag() -> None:
    df = compute_sequence_kl_records(
        checkpoint_id="A-S1-M3-mid-s0-k50",
        probe="P1",
        prompt_ids=["p0", "p0", "p1", "p1", "p2", "p2"],
        sample_indices=[0, 1, 0, 1, 0, 1],
        token_kl_list=[np.array([0.01, 0.02])] * 6,
        token_entropy_pi_list=[np.array([1.2, 1.4])] * 6,
        token_entropy_pi0_list=[np.array([1.5, 1.5])] * 6,
        direction="forward",
    )
    agg_above = aggregate_per_prompt_kl(df, "kl_per_token", noise_floor=0.001, n_resamples=200)
    assert abs(agg_above["mean"] - 0.015) < 1e-9
    assert agg_above["below_noise_floor_3x"] is False

    agg_below = aggregate_per_prompt_kl(df, "kl_per_token", noise_floor=0.01, n_resamples=200)
    assert agg_below["below_noise_floor_3x"] is True
