#!/usr/bin/env python3
"""Steps 3-5: Compile resolved verl configs, budget estimate, and portable launchers for the grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kl_forgetting.training.launcher import generate_run_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate verl configs, budget plan & launch manifest.")
    parser.add_argument("--out-dir", default="runs/generated")
    parser.add_argument("--tiers", nargs="*", default=None, help="Filter tiers: P A A-rep B C D")
    parser.add_argument("--sizes", nargs="*", default=None, help="Filter sizes: S1 S2 S3 S4 S5")
    parser.add_argument(
        "--budget-cut",
        type=int,
        default=0,
        choices=[0, 1, 2, 3],
        help="0=full(96), 1=drop D(88), 2=drop D+B(84), 3=drop D+B+S4-low(80); A-rep is NEVER dropped.",
    )
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--nnodes", type=int, default=1)
    args = parser.parse_args()

    rows = generate_run_artifacts(
        out_dir=args.out_dir,
        tiers=args.tiers,
        sizes=args.sizes,
        budget_cut_level=args.budget_cut,
        n_gpus_per_node=args.gpus_per_node,
        nnodes=args.nnodes,
    )
    budget = json.loads((Path(args.out_dir) / "budget_estimate.json").read_text(encoding="utf-8"))
    print(f"Generated {len(rows)} configs in {args.out_dir} (budget_cut={args.budget_cut}):")
    print(
        f"  Estimated compute ({args.gpus_per_node} GPUs/node): "
        f"{budget['train_node_hours']} train + {budget['meas_node_hours']} meas = "
        f"{budget['total_node_hours']} node-hours ({budget['total_gpu_hours']} GPU-hours)"
    )
    for tier, info in budget["by_tier"].items():
        print(
            f"  - Tier {tier:5s}: {info['runs']:2d} runs | "
            f"train={info['train_node_hours']} nh | meas={info['meas_node_hours']} nh"
        )


if __name__ == "__main__":
    main()
