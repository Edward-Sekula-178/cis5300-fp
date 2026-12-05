"""Checkpoint measurement orchestrator with S4/S5 cost control and tidy Parquet serialization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from kl_forgetting.config import RunSpec


@dataclass(frozen=True)
class MeasurementPlan:
    checkpoint_id: str
    step: int
    run_token_kl: bool
    run_weight_deltas: bool
    run_fisher_distance: bool
    run_answer_kl: bool
    run_cka: bool
    run_full_forgetting: bool
    run_grad_alignment: bool
    run_linear_probes: bool


def build_measurement_plan(run: RunSpec, step: int) -> MeasurementPlan:
    """Determine exact measurements to run for (run, step) respecting S4/S5 cost control."""
    heavy = run.run_heavy_measurements(step)
    return MeasurementPlan(
        checkpoint_id=run.checkpoint_id(step),
        step=step,
        run_token_kl=True,
        run_weight_deltas=True,
        run_fisher_distance=True,
        run_answer_kl=heavy,
        run_cka=heavy,
        run_full_forgetting=heavy,
        run_grad_alignment=(step == 0),
        run_linear_probes=(step == run.total_steps),
    )


def make_metric_row(
    run: RunSpec,
    step: int,
    probe: str,
    metric_name: str,
    value: float,
    ci_low: float | None = None,
    ci_high: float | None = None,
    below_noise_floor_3x: bool = False,
) -> dict[str, Any]:
    """Construct a single tidy row conforming to the metrics.parquet schema."""
    return {
        "run_id": run.run_id,
        "checkpoint_id": run.checkpoint_id(step),
        "tier": run.tier,
        "task": run.task,
        "size": run.size,
        "method": run.method,
        "lr": run.lr_code,
        "learning_rate": run.learning_rate,
        "seed": run.seed,
        "lora_rank": run.lora_rank if run.lora_rank is not None else 0,
        "step": int(step),
        "is_final": bool(step == run.total_steps),
        "probe": probe,
        "metric_name": metric_name,
        "value": float(value),
        "ci_low": float(ci_low) if ci_low is not None else float("nan"),
        "ci_high": float(ci_high) if ci_high is not None else float("nan"),
        "below_noise_floor_3x": bool(below_noise_floor_3x),
    }


def append_metrics_parquet(rows: list[dict[str, Any]], parquet_path: str | Path) -> Path:
    path = Path(parquet_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(rows)
    if path.exists():
        old_df = pd.read_parquet(path)
        combined = pd.concat([old_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["checkpoint_id", "probe", "metric_name"], keep="last"
        )
    else:
        combined = new_df
    tmp_path = path.with_suffix(".parquet.tmp")
    combined.to_parquet(tmp_path, index=False)
    tmp_path.replace(path)
    return path


def write_metric_shard(
    rows: list[dict[str, Any]],
    shard_dir: str | Path,
    checkpoint_id: str,
) -> Path:
    """Atomically write one checkpoint's metric rows to its own Parquet shard (parallel-safe)."""
    out_dir = Path(shard_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_path = out_dir / f"{checkpoint_id}.parquet"
    tmp_path = out_dir / f".{checkpoint_id}.parquet.tmp"
    pd.DataFrame(rows).to_parquet(tmp_path, index=False)
    tmp_path.replace(shard_path)
    return shard_path


def merge_parquet_shards(
    shard_dir: str | Path,
    out_parquet: str | Path,
    dedup_cols: list[str] | None = None,
) -> Path | None:
    """Merge all `.parquet` shards in `shard_dir` deterministically into `out_parquet`."""
    sdir = Path(shard_dir)
    if not sdir.exists():
        return None
    shard_files = sorted(p for p in sdir.glob("*.parquet") if not p.name.startswith("."))
    if not shard_files:
        return None
    frames = [pd.read_parquet(p) for p in shard_files]
    combined = pd.concat(frames, ignore_index=True)
    if dedup_cols:
        present = [c for c in dedup_cols if c in combined.columns]
        if present:
            combined = combined.drop_duplicates(subset=present, keep="last")
    out = Path(out_parquet)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")
    combined.to_parquet(tmp, index=False)
    tmp.replace(out)
    return out
