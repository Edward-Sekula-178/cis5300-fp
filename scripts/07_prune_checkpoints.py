#!/usr/bin/env python3
"""Step 7: Post-measurement checkpoint pruning (keep step 0, matched-KL checkpoints, and final)."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from kl_forgetting.analysis.schema import pivot_checkpoint_metrics
from kl_forgetting.analysis.stats_tests import analyze_matched_kl_h3
from kl_forgetting.config import build_run_grid
from kl_forgetting.training.launcher import select_checkpoints_to_keep


def main() -> None:
    parser = argparse.ArgumentParser(description="Prune intermediate checkpoints after measurement.")
    parser.add_argument("--metrics", required=True, help="Path to completed metrics.parquet")
    parser.add_argument("--checkpoints-root", default="checkpoints")
    parser.add_argument("--execute", action="store_true", help="Actually delete pruned directories (default dry-run)")
    args = parser.parse_args()

    df = pd.read_parquet(args.metrics)
    wide = pivot_checkpoint_metrics(df)
    matched_df, _ = analyze_matched_kl_h3(wide)

    matched_by_run: dict[str, set[int]] = {}
    if not matched_df.empty:
        for run_id, g in matched_df.groupby("run_id"):
            matched_by_run[str(run_id)] = {int(s) for s in g["step"].tolist()}

    root = Path(args.checkpoints_root)
    kept, pruned = 0, 0
    for run in build_run_grid():
        keep_steps = select_checkpoints_to_keep(run, matched_by_run.get(run.run_id))
        run_dir = root / run.run_id
        if not run_dir.exists():
            continue
        for step in run.checkpoint_steps:
            ckpt_dir = run_dir / f"step_{step}"
            if not ckpt_dir.exists():
                continue
            if step in keep_steps:
                kept += 1
            else:
                pruned += 1
                if args.execute:
                    shutil.rmtree(ckpt_dir)
                else:
                    print(f"[DRY-RUN] Would prune {ckpt_dir}")

    print(f"Summary: kept={kept}, pruned={pruned} (execute={args.execute})")


if __name__ == "__main__":
    main()
