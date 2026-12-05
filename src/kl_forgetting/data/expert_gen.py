"""M1 Expert SFT dataset generation for T1 (reference game engines) and T2 (reference math)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from kl_forgetting.envs.curriculum import T1Curriculum


def generate_t1_expert_dataset(
    num_examples: int = 64_000,
    seed: int = 100001,
    held_out_signatures: set[tuple[str, str]] | None = None,
    out_parquet: str | Path | None = None,
) -> pd.DataFrame:
    """Generate M1 expert SFT trajectories for T1 using each game's reference solver.

    64,000 examples corresponds to 1,000 SFT steps at global batch size 64.
    Strictly excludes any position appearing in `held_out_signatures` (P1).
    """
    curriculum = T1Curriculum()
    excluded = held_out_signatures or set()
    positions = curriculum.generate_positions(
        n=num_examples,
        seed=seed,
        split_name="train",
        deduplicate=False,
        exclude_signatures=excluded,
    )

    rows: list[dict[str, Any]] = []
    for pos in positions:
        if (pos["game"], pos["state_text"]) in excluded:
            continue
        response = f"Analyzing the current {pos['game']} position, the optimal move is:\n<move>{pos['expert_move']}</move>"
        rows.append(
            {
                "prompt_id": pos["prompt_id"],
                "task": "T1",
                "game": pos["game"],
                "prompt": pos["prompt"],
                "response": response,
                "expert_move": pos["expert_move"],
                "legal_moves": pos["legal_moves"],
            }
        )

    df = pd.DataFrame(rows)
    if out_parquet is not None:
        out_path = Path(out_parquet)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False)
    return df


def format_t2_expert_dataset(
    train_items: list[dict[str, Any]],
    out_parquet: str | Path | None = None,
) -> pd.DataFrame:
    """Format T2 GSM8K + MATH L1-3 reference solutions for M1 SFT."""
    rows = [
        {
            "prompt_id": it["prompt_id"],
            "task": "T2",
            "source": it["source"],
            "prompt": it["prompt"],
            "response": it["reference_solution"],
            "ground_truth": it["ground_truth"],
        }
        for it in train_items
    ]
    df = pd.DataFrame(rows)
    if out_parquet is not None:
        out_path = Path(out_parquet)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False)
    return df
