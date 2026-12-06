"""Tests for multi-turn T1 self-play, M2 RFT driver, reduced-budget estimator, and measurement helpers."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from kl_forgetting.config import build_run_grid, estimate_compute_budget
from kl_forgetting.measurement.forgetting import build_lm_eval_commands, extract_p3_answer
from kl_forgetting.training.rft_driver import build_rft_round_schedule, run_rft_loop
from kl_forgetting.training.self_play import T1SelfPlayRolloutManager
from kl_forgetting.training.verl_config import (
    build_verl_command,
    build_verl_config,
    write_verl_config,
)


def _first_legal_from_prompt(prompt: str) -> str:
    m = re.search(r"Legal Moves \(\d+\):\s*([^\n]+)", prompt)
    assert m is not None
    first = m.group(1).split(",")[0].strip()
    return f"<move>{first}</move>"


def test_t1_self_play_opponent_mix_and_illegal_forfeit() -> None:
    mgr = T1SelfPlayRolloutManager(frozen_base_prob=0.20, max_plies=40)

    # Legal policy plays Nim episodes cleanly with ~20% frozen-base mix
    summary = mgr.run_episode_batch(
        n_episodes=100,
        policy_generate=lambda prompts: [_first_legal_from_prompt(p) for p in prompts],
        frozen_base_generate=lambda prompts: [_first_legal_from_prompt(p) for p in prompts],
        seed=42,
        games=["nim"] * 100,
    )
    assert summary.n_episodes == 100
    assert 0.10 <= summary.frozen_base_fraction <= 0.32
    assert summary.illegal_rate == 0.0
    assert len(summary.records) > 0

    # Illegal move immediately forfeits with reward -0.5
    bad_summary = mgr.run_episode_batch(
        n_episodes=8,
        policy_generate=lambda prompts: ["<move>ILLEGAL</move>" for _ in prompts],
        frozen_base_generate=lambda prompts: [_first_legal_from_prompt(p) for p in prompts],
        seed=7,
        games=["tictactoe"] * 8,
    )
    assert bad_summary.illegal_rate == 1.0
    assert abs(bad_summary.mean_reward - (-0.5)) < 1e-12


def test_m2_rft_round_schedule_and_dry_run(tmp_path: Path) -> None:
    runs = {r.run_id: r for r in build_run_grid()}
    r_full = runs["A-S1-M2-mid-s0"]
    sched = build_rft_round_schedule(r_full, m1_total_response_tokens=500_000)
    assert len(sched) == 10
    assert sched[0].warmup_steps == 20
    assert all(r.warmup_steps == 0 for r in sched[1:])
    assert sum(r.target_response_tokens for r in sched) == 500_000
    assert sched[0].checkpoint_steps_in_round == (20, 50, 100)

    # Pilot M2 run has 2 rounds (200 steps)
    r_pilot = runs["P-S1-M2-mid-s0"]
    cfg = build_verl_config(r_pilot, "train.parquet", "val.parquet", output_root=str(tmp_path / "ckpts"))
    cfg_path = write_verl_config(cfg, tmp_path / "pilot_m2.yaml")
    budgets_path = tmp_path / "token_budgets.json"
    budgets_path.write_text(json.dumps({"T1": {"m1_total_response_tokens": 500_000}}), encoding="utf-8")

    logs = run_rft_loop(
        run=r_pilot,
        base_verl_config_path=cfg_path,
        prompt_pool_parquet=tmp_path / "unused.parquet",
        token_budgets_path=budgets_path,
        n_gpus_per_node=4,
        dry_run=True,
    )
    assert len(logs) == 2
    assert logs[0]["target_response_tokens"] == 50_000


def test_reduced_budget_estimator_and_hardware_invariant_verl() -> None:
    b0 = estimate_compute_budget(build_run_grid(budget_cut_level=0), gpus_per_node=8)
    b1 = estimate_compute_budget(build_run_grid(budget_cut_level=1), gpus_per_node=8)
    b2 = estimate_compute_budget(build_run_grid(budget_cut_level=2), gpus_per_node=8)
    b3 = estimate_compute_budget(build_run_grid(budget_cut_level=3), gpus_per_node=8)
    b3_4gpu = estimate_compute_budget(build_run_grid(budget_cut_level=3), gpus_per_node=4)

    assert b0["total_gpu_hours"] > b1["total_gpu_hours"] > b2["total_gpu_hours"] > b3["total_gpu_hours"]
    assert abs(float(b3_4gpu["total_node_hours"]) - 2.0 * float(b3["total_node_hours"])) < 0.5

    # Hardware-invariant global batch=64 across 1, 2, 4, 8 GPUs
    runs = {r.run_id: r for r in build_run_grid()}
    for gpus in (1, 2, 4, 8):
        cfg = build_verl_config(runs["A-S2-M3-mid-s0"], "train.parquet", "val.parquet", n_gpus_per_node=gpus)
        assert cfg["data"]["train_batch_size"] == 64
        assert cfg["actor_rollout_ref"]["actor"]["ppo_mini_batch_size"] == 64
        assert 64 % (cfg["actor_rollout_ref"]["actor"]["ppo_micro_batch_size_per_gpu"] * gpus) == 0
        assert cfg["actor_rollout_ref"]["rollout"]["self_play"]["frozen_base_opponent_prob"] == 0.20

    # M2 routes to rft_driver
    m2_cmd = build_verl_command(runs["A-S1-M2-mid-s0"], "runs/A-S1-M2-mid-s0.yaml", n_gpus_per_node=4)
    assert "kl_forgetting.training.rft_driver" in m2_cmd


def test_lm_eval_commands_and_p3_answer_extraction() -> None:
    cmds_a = build_lm_eval_commands("Qwen/Qwen3-0.6B", "evals/out", tier="A")
    cmds_c = build_lm_eval_commands("Qwen/Qwen3-0.6B", "evals/out", tier="C")
    assert len(cmds_a) == 7
    assert len(cmds_c) == 6
    assert all("gsm8k" not in c for c in cmds_c)
    # Only generative tasks receive --gen_kwargs
    mmlu_cmds = [c for c in cmds_a if "--tasks mmlu" in c]
    assert all("--gen_kwargs" not in c for c in mmlu_cmds)
    gsm_cmds = [c for c in cmds_a if "--tasks gsm8k" in c]
    assert len(gsm_cmds) == 1 and "--gen_kwargs" in gsm_cmds[0]
    assert all("kl_forgetting.measurement.lm_eval_cli" in c for c in cmds_a)

    lean_cmds = build_lm_eval_commands("Qwen/Qwen3-0.6B", "evals/out", tier="A", lean_mode=True)
    assert len(lean_cmds) == 7
    assert any("--tasks mmlu" in c and "--limit 300" in c for c in lean_cmds)
    assert any("--tasks gsm8k" in c and "--limit 150" in c for c in lean_cmds)

    assert extract_p3_answer("Reasoning... The answer is B.", "mc_letter") == "B"
    assert extract_p3_answer("Steps -> \\boxed{42}", "math") == "42"
    assert extract_p3_answer("Best move: <move>24/18 13/8</move>", "move") == "24/18 13/8"


def test_per_benchmark_pinsker_lookup() -> None:
    from kl_forgetting.analysis.stats_tests import analyze_endogeneity_pinsker_h2

    wide = pd.DataFrame(
        [
            {
                "checkpoint_id": "A-S1-M1-mid-s0-k1000",
                "tier": "A",
                "size": "S1",
                "method": "M1",
                "is_final": True,
                "P3__answer_kl_forward": 0.5,
                "P3__answer_tv": 0.4,
                "P3__answer_kl_forward_mmlu": 0.2,
                "P3__answer_tv_mmlu": 0.25,
                "eval__forgetting_abs_mmlu_0shot": 0.10,
            }
        ]
    )
    res = analyze_endogeneity_pinsker_h2(wide)
    assert len(res) == 1
    assert res.iloc[0]["p3_source_col"] == "P3__answer_kl_forward_mmlu"
    assert abs(res.iloc[0]["mean_tv"] - 0.25) < 1e-12
