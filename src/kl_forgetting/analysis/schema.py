"""Canonical schemas and validators for metrics.parquet and per_prompt_kl.parquet."""

from __future__ import annotations

import pandas as pd

METRICS_REQUIRED_COLUMNS: tuple[str, ...] = (
    "run_id",
    "checkpoint_id",
    "tier",
    "task",
    "size",
    "method",
    "lr",
    "seed",
    "step",
    "probe",
    "metric_name",
    "value",
    "ci_low",
    "ci_high",
)

PER_PROMPT_REQUIRED_COLUMNS: tuple[str, ...] = (
    "checkpoint_id",
    "probe",
    "direction",
    "prompt_id",
    "sample_index",
    "num_tokens",
    "kl_sum",
    "kl_per_token",
    "entropy_pi",
    "entropy_pi0",
)


def validate_metrics_df(df: pd.DataFrame) -> None:
    missing = [c for c in METRICS_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"metrics.parquet missing required columns: {missing}")


def validate_per_prompt_df(df: pd.DataFrame) -> None:
    missing = [c for c in PER_PROMPT_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"per_prompt_kl.parquet missing required columns: {missing}")


def pivot_checkpoint_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot tidy metrics.parquet into one wide row per checkpoint_id.

    Columns for metric values are named '{probe}__{metric_name}'.
    """
    validate_metrics_df(df)
    meta_cols = [
        c
        for c in (
            "run_id",
            "checkpoint_id",
            "tier",
            "task",
            "size",
            "method",
            "lr",
            "learning_rate",
            "seed",
            "lora_rank",
            "step",
            "is_final",
        )
        if c in df.columns
    ]
    meta = df[meta_cols].drop_duplicates(subset=["checkpoint_id"]).set_index("checkpoint_id")
    work = df.copy()
    work["col_key"] = work["probe"].astype(str) + "__" + work["metric_name"].astype(str)
    wide = work.pivot_table(index="checkpoint_id", columns="col_key", values="value", aggfunc="first")
    return meta.join(wide).reset_index()
