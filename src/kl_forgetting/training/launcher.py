"""Portable job manifest and SLURM/local launcher generator for the 96-run grid."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

from kl_forgetting.config import (
    RunSpec,
    SizeCode,
    TierCode,
    build_run_grid,
    estimate_compute_budget,
)
from kl_forgetting.training.verl_config import (
    build_verl_command,
    build_verl_config,
    write_verl_config,
)


def generate_run_artifacts(
    out_dir: str | Path = "runs/generated",
    tiers: list[TierCode] | None = None,
    sizes: list[SizeCode] | None = None,
    budget_cut_level: int = 0,
    n_gpus_per_node: int = 8,
    nnodes: int = 1,
) -> list[dict[str, object]]:
    """Compile resolved verl configs, compute-budget estimate, and launch scripts."""
    root = Path(out_dir)
    cfg_dir = root / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    runs = build_run_grid(tiers=tiers, budget_cut_level=budget_cut_level)
    if sizes is not None:
        allowed_sizes = set(sizes)
        runs = [r for r in runs if r.size in allowed_sizes]
    manifest_rows: list[dict[str, object]] = []

    for run in runs:
        train_file = f"artifacts/datasets/{run.task}_{run.method}_train.parquet"
        val_file = f"artifacts/frozen/P1_{run.task}.parquet"
        cfg = build_verl_config(
            run=run,
            train_data_path=train_file,
            val_data_path=val_file,
            n_gpus_per_node=n_gpus_per_node,
            nnodes=nnodes,
        )
        cfg_path = write_verl_config(cfg, cfg_dir / f"{run.run_id}.yaml")
        cmd = build_verl_command(run, cfg_path, n_gpus_per_node=n_gpus_per_node)
        manifest_rows.append(
            {
                "run_id": run.run_id,
                "tier": run.tier,
                "task": run.task,
                "size": run.size,
                "method": run.method,
                "lr_code": run.lr_code,
                "learning_rate": run.learning_rate,
                "seed": run.seed,
                "lora_rank": run.lora_rank,
                "execution_phase": run.execution_phase,
                "include_in_analysis": run.include_in_analysis,
                "total_steps": run.total_steps,
                "checkpoint_steps": list(run.checkpoint_steps),
                "config_path": str(cfg_path),
                "command": shlex.join(cmd),
            }
        )

    manifest_path = root / "grid_manifest.json"
    manifest_path.write_text(json.dumps(manifest_rows, indent=2) + "\n", encoding="utf-8")

    budget = estimate_compute_budget(runs, gpus_per_node=n_gpus_per_node)
    budget["budget_cut_level"] = budget_cut_level
    (root / "budget_estimate.json").write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")

    # Also write a portable SLURM array template
    slurm_script = root / "submit_slurm_array.sh"
    slurm_script.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "#SBATCH --job-name=kl-forgetting",
                f"#SBATCH --nodes={nnodes}",
                f"#SBATCH --gpus-per-node={n_gpus_per_node}",
                "#SBATCH --cpus-per-task=64",
                "#SBATCH --mem=0",
                "#SBATCH --output=logs/%x_%A_%a.out",
                "set -euo pipefail",
                f'MANIFEST="{manifest_path}"',
                'CMD=$(python3 -c "import json, os; rows=json.load(open(\'$MANIFEST\')); print(rows[int(os.environ[\'SLURM_ARRAY_TASK_ID\'])][\'command\'])")',
                'echo "Running task $SLURM_ARRAY_TASK_ID: $CMD"',
                "eval $CMD",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return manifest_rows


def select_checkpoints_to_keep(
    run: RunSpec,
    matched_kl_steps: set[int] | None = None,
) -> set[int]:
    """Retention policy: keep step 0, matched-KL checkpoints, and final checkpoint only."""
    keep = {0, run.total_steps}
    if matched_kl_steps:
        keep.update(matched_kl_steps)
    return keep


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate verl configs & launch manifest for the study grid.")
    parser.add_argument("--out-dir", default="runs/generated")
    parser.add_argument("--tiers", nargs="*", default=None)
    parser.add_argument("--budget-cut", type=int, default=0, choices=[0, 1, 2, 3])
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--nnodes", type=int, default=1)
    args = parser.parse_args()
    rows = generate_run_artifacts(
        out_dir=args.out_dir,
        tiers=args.tiers,
        budget_cut_level=args.budget_cut,
        n_gpus_per_node=args.gpus_per_node,
        nnodes=args.nnodes,
    )
    print(f"Generated {len(rows)} run configs in {args.out_dir}")


if __name__ == "__main__":
    main()
