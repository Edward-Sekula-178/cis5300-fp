#!/usr/bin/env python3
"""Inspect or execute the measurement plan for a checkpoint (respecting S4/S5 cost control)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from kl_forgetting.config import build_run_grid
from kl_forgetting.measurement.engine import measure_checkpoint
from kl_forgetting.measurement.runner import build_measurement_plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Show or execute checkpoint measurement plan.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--checkpoint-path", default=None, help="Path to saved checkpoint directory")
    parser.add_argument("--frozen-dir", default="artifacts/frozen")
    parser.add_argument("--step0-root", default="artifacts/step0")
    parser.add_argument("--metrics", default="metrics.parquet")
    parser.add_argument("--per-prompt-kl", default="artifacts/per_prompt_kl.parquet")
    parser.add_argument("--metrics-shard-dir", default=None, help="Write parallel-safe shard instead of appending")
    parser.add_argument("--per-prompt-shard-dir", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--evals-root", default="evals")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--execute", action="store_true", help="Run GPU measurements & append metrics.parquet")
    args = parser.parse_args()

    runs = {r.run_id: r for r in build_run_grid()}
    if args.run_id not in runs:
        raise SystemExit(f"Unknown run_id: {args.run_id}")
    run = runs[args.run_id]
    plan = build_measurement_plan(run, args.step)
    print(json.dumps(asdict(plan), indent=2))

    if args.execute:
        ckpt_path = args.checkpoint_path or f"checkpoints/{run.run_id}/step_{args.step}"
        rows = measure_checkpoint(
            run=run,
            step=args.step,
            checkpoint_path=ckpt_path,
            frozen_dir=args.frozen_dir,
            step0_root=args.step0_root,
            metrics_parquet=args.metrics,
            per_prompt_parquet=args.per_prompt_kl,
            evals_root=args.evals_root,
            device=args.device,
            metrics_shard_dir=args.metrics_shard_dir,
            per_prompt_shard_dir=args.per_prompt_shard_dir,
            skip_if_exists=args.skip_existing,
        )
        print(f"Recorded {len(rows)} metric rows for {plan.checkpoint_id}")


if __name__ == "__main__":
    main()
