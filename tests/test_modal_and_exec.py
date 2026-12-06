"""Tests for parallel shard merging, GRPO/SFT executor math, and Modal routing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kl_forgetting.config import build_run_grid
from kl_forgetting.measurement.runner import (
    make_metric_row,
    merge_parquet_shards,
    write_metric_shard,
)
from kl_forgetting.training.exec_runner import (
    _compute_grpo_advantages,
    _lr_multiplier,
)


def test_parallel_shard_write_and_merge(tmp_path: Path) -> None:
    runs = build_run_grid(tiers=["P"])
    shard_dir = tmp_path / "shards"

    for r in runs[:2]:
        rows = [
            make_metric_row(r, 100, "P1", "kl_forward_per_token", 0.05),
            make_metric_row(r, 100, "P2", "kl_teacher_forced_per_token", 0.02),
        ]
        write_metric_shard(rows, shard_dir, r.checkpoint_id(100))

    # Overwrite one shard to verify deduplication keeps latest cleanly
    updated = [make_metric_row(runs[0], 100, "P1", "kl_forward_per_token", 0.09)]
    write_metric_shard(updated, shard_dir, runs[0].checkpoint_id(100))

    out_path = tmp_path / "metrics.parquet"
    merged = merge_parquet_shards(
        shard_dir, out_path, dedup_cols=["checkpoint_id", "probe", "metric_name"]
    )
    assert merged is not None and merged.exists()
    df = pd.read_parquet(merged)
    assert len(df) == 3
    v0 = df[
        (df["checkpoint_id"] == runs[0].checkpoint_id(100))
        & (df["metric_name"] == "kl_forward_per_token")
    ]["value"].iloc[0]
    assert pytest.approx(v0) == 0.09


def test_lr_schedule_20_step_warmup_then_constant() -> None:
    assert pytest.approx(_lr_multiplier(0, warmup_steps=20)) == 1.0 / 20.0
    assert pytest.approx(_lr_multiplier(9, warmup_steps=20)) == 10.0 / 20.0
    assert pytest.approx(_lr_multiplier(19, warmup_steps=20)) == 1.0
    assert pytest.approx(_lr_multiplier(20, warmup_steps=20)) == 1.0
    assert pytest.approx(_lr_multiplier(999, warmup_steps=20)) == 1.0


def test_grpo_advantages_group_mean_subtracted_no_std_division() -> None:
    # Two groups of 4: group 0 has std 1.0, group 1 has std 10.0
    # Without std division, advantages must NOT be normalized to unit variance
    rewards = np.array([0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 20.0, 20.0])
    adv = _compute_grpo_advantages(rewards, group_size=4)
    np.testing.assert_allclose(adv[:4], [-1.0, -1.0, 1.0, 1.0])
    np.testing.assert_allclose(adv[4:], [-10.0, -10.0, 10.0, 10.0])


def test_modal_app_lpt_ordering_and_gpu_routing() -> None:
    import sys

    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import modal_app

    runs = build_run_grid(budget_cut_level=0)
    ordered = modal_app._sort_runs_lpt(runs)
    # Longest jobs (S5 M4/M3) must come first to minimize parallel makespan
    assert ordered[0].size == "S5"
    assert ordered[0].method == "M4"
    assert ordered[-1].size == "S1"
    assert ordered[-1].method == "M1"

    assert modal_app._select_train_fn("S1") is modal_app.train_run_1gpu
    assert modal_app._select_train_fn("S2") is modal_app.train_run_1gpu
    assert modal_app._select_train_fn("S3") is modal_app.train_run_2gpu
    assert modal_app._select_train_fn("S4") is modal_app.train_run_4gpu
    assert modal_app._select_train_fn("S5") is modal_app.train_run_8gpu
    assert modal_app._select_measure_fn("S4") is modal_app.measure_ckpt_1gpu
    assert modal_app._select_measure_fn("S5") is modal_app.measure_ckpt_2gpu

    # Lean mode (budget_cut_level=4): <$100 L40S/A100-80GB mix
    lean_runs = build_run_grid(budget_cut_level=4)
    assert len(lean_runs) == 20
    assert {r.size for r in lean_runs} == {"S1", "S2", "S3"}
    assert {r.method for r in lean_runs} == {"M1", "M2", "M3", "M4"}
    assert {r.tier for r in lean_runs} == {"A", "C"}
    assert all(r.lean_mode for r in lean_runs)
    assert modal_app._select_train_fn("S1", lean_mode=True) is modal_app.train_run_l40s
    assert modal_app._select_train_fn("S2", lean_mode=True) is modal_app.train_run_a100_1gpu
    assert modal_app._select_train_fn("S3", lean_mode=True) is modal_app.train_run_a100_2gpu
    assert modal_app._select_measure_fn("S1", lean_mode=True) is modal_app.measure_ckpt_l40s
    assert modal_app._select_measure_fn("S3", lean_mode=True) is modal_app.measure_ckpt_a100
    assert modal_app._select_step0_fn("S2", lean_mode=True) is modal_app.step0_baseline_l40s
    assert modal_app._select_step0_fn("S3", lean_mode=True) is modal_app.step0_baseline_a100
