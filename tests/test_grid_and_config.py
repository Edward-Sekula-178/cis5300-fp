"""Verify exact 96-run grid, LR multipliers, budget cuts, cost control, and verl compilation."""

from __future__ import annotations

from kl_forgetting.config import build_run_grid
from kl_forgetting.measurement.runner import build_measurement_plan
from kl_forgetting.training.verl_config import build_verl_config


def test_exact_96_run_grid_and_tier_counts() -> None:
    runs = build_run_grid()
    assert len(runs) == 96
    analysis_runs = [r for r in runs if r.include_in_analysis]
    assert len(analysis_runs) == 92

    counts: dict[str, int] = {}
    for r in runs:
        counts[r.tier] = counts.get(r.tier, 0) + 1
    assert counts == {"P": 4, "A": 48, "A-rep": 16, "B": 4, "C": 16, "D": 8}

    # All 92 analysis runs x 9 checkpoints = 828 checkpoints
    total_analysis_ckpts = sum(len(r.checkpoint_steps) for r in analysis_runs)
    assert total_analysis_ckpts == 828

    # Unique run IDs and canonical examples from brief
    ids = {r.run_id for r in runs}
    assert len(ids) == 96
    assert "A-S3-M3-mid-s0" in ids
    assert "D-S2-M1-mid-s0-r16" in ids


def test_learning_rate_scaling() -> None:
    runs = {r.run_id: r for r in build_run_grid()}
    assert abs(runs["A-S1-M1-mid-s0"].learning_rate - 1.0e-5) < 1e-12
    assert abs(runs["A-S4-M1-mid-s0"].learning_rate - 5.0e-6) < 1e-12  # 0.5x for S4
    assert abs(runs["B-S5-M3-mid-s0"].learning_rate - 5.0e-7) < 1e-12  # 0.5x for S5
    assert abs(runs["D-S2-M1-mid-s0-r16"].learning_rate - 1.0e-4) < 1e-12  # 10x for LoRA
    assert abs(runs["D-S3-M3-mid-s0-r128"].learning_rate - 1.0e-5) < 1e-12  # 10x for LoRA


def test_budget_cut_order_never_drops_a_rep() -> None:
    c1 = build_run_grid(budget_cut_level=1)
    assert len(c1) == 88
    assert all(r.tier != "D" for r in c1)
    assert sum(1 for r in c1 if r.tier == "A-rep") == 16

    c2 = build_run_grid(budget_cut_level=2)
    assert len(c2) == 84
    assert all(r.tier not in ("D", "B") for r in c2)
    assert sum(1 for r in c2 if r.tier == "A-rep") == 16

    c3 = build_run_grid(budget_cut_level=3)
    assert len(c3) == 80
    assert not any(r.tier == "A" and r.size == "S4" and r.lr_code == "low" for r in c3)
    assert sum(1 for r in c3 if r.tier == "A-rep") == 16


def test_verl_config_mapping_exact_hyperparameters() -> None:
    runs = {r.run_id: r for r in build_run_grid()}

    # GRPO M4 (KL penalty beta=0.05, k3 estimator, no std norm, constant token norm)
    cfg_m4 = build_verl_config(runs["A-S3-M4-mid-s0"], "train.parquet", "val.parquet")
    assert cfg_m4["algorithm"]["adv_estimator"] == "grpo"
    assert cfg_m4["algorithm"]["norm_adv_by_std_in_grpo"] is False
    assert cfg_m4["actor_rollout_ref"]["actor"]["loss_agg_mode"] == "seq-mean-token-sum-norm"
    assert cfg_m4["actor_rollout_ref"]["actor"]["use_kl_loss"] is True
    assert cfg_m4["actor_rollout_ref"]["actor"]["kl_loss_coef"] == 0.05
    assert cfg_m4["actor_rollout_ref"]["actor"]["kl_loss_type"] == "low_var_kl"
    assert cfg_m4["actor_rollout_ref"]["actor"]["optim"]["weight_decay"] == 0.0
    assert cfg_m4["actor_rollout_ref"]["actor"]["optim"]["betas"] == [0.9, 0.95]
    assert cfg_m4["data"]["apply_chat_template_kwargs"]["enable_thinking"] is False

    # GRPO M3 (beta=0)
    cfg_m3 = build_verl_config(runs["C-S2-M3-high-s0"], "train.parquet", "val.parquet")
    assert cfg_m3["actor_rollout_ref"]["actor"]["use_kl_loss"] is False
    assert cfg_m3["actor_rollout_ref"]["actor"]["kl_loss_coef"] == 0.0
    assert cfg_m3["actor_rollout_ref"]["rollout"]["response_length"] == 1024  # T2 max new tokens

    # Tier D LoRA SFT
    cfg_d = build_verl_config(runs["D-S2-M1-mid-s0-r16"], "train.parquet", "val.parquet")
    assert cfg_d["model"]["lora_rank"] == 16
    assert cfg_d["model"]["lora_alpha"] == 32
    assert cfg_d["optim"]["weight_decay"] == 0.0


def test_s4_s5_cost_control_plan() -> None:
    runs = {r.run_id: r for r in build_run_grid()}
    r_s4 = runs["A-S4-M3-mid-s0"]
    assert build_measurement_plan(r_s4, 0).run_full_forgetting is True
    assert build_measurement_plan(r_s4, 10).run_full_forgetting is False
    assert build_measurement_plan(r_s4, 10).run_token_kl is True
    assert build_measurement_plan(r_s4, 50).run_full_forgetting is True
    assert build_measurement_plan(r_s4, 200).run_cka is True
    assert build_measurement_plan(r_s4, 500).run_linear_probes is True
