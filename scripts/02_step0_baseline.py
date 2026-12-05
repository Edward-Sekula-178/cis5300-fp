#!/usr/bin/env python3
"""Step 2: Plan or execute Step-0 base-model measurements for S1-S5.

Generates per-size step-0 plans (default) or executes them on GPU (`--execute`):
- Reverse-KL base samples (4/prompt on P1, P3, P4; reused for all checkpoints of that size)
- Answer-KL base samples (16/prompt on P1, P3; reused for all checkpoints of that size)
- Diagonal true Fisher on P2 and P3 (1,024 pi0 samples each)
- Step-0 gradient alignment (T1/T2 vs P3)
- Noise floors (eager vs sdpa, different batch sizes, on P1-P4)
- Base lm-evaluation-harness benchmark scores (run twice on S1 for pilot reproducibility check)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kl_forgetting.config import MODELS
from kl_forgetting.measurement.engine import run_step0_baseline_for_size
from kl_forgetting.measurement.forgetting import build_lm_eval_commands


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or execute Step-0 baseline measurements.")
    parser.add_argument("--out-dir", default="runs/step0")
    parser.add_argument("--frozen-dir", default="artifacts/frozen")
    parser.add_argument("--step0-root", default="artifacts/step0")
    parser.add_argument("--evals-root", default="evals")
    parser.add_argument("--sizes", nargs="*", default=list(MODELS.keys()))
    parser.add_argument("--execute", action="store_true", help="Run actual GPU measurements (default writes plan only)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan = {}

    for size in args.sizes:
        spec = MODELS[size]
        tp = 1 if spec.params_b <= 4.0 else (2 if spec.params_b <= 8.0 else 4)
        eval_cmds = build_lm_eval_commands(
            checkpoint_path=spec.hf_id,
            output_dir=Path(args.evals_root) / f"step0_{size}",
            tier="A",
            tensor_parallel_size=tp,
        )
        plan[size] = {
            "hf_id": spec.hf_id,
            "params_b": spec.params_b,
            "tasks": [
                "sample_reverse_kl_responses(P1,P3,P4,n=4,temp=1.0,enable_thinking=False)",
                "sample_answer_kl_responses(P1,P3,n=16,temp=1.0,enable_thinking=False)",
                "estimate_true_diagonal_fisher(P2,n=1024)",
                "estimate_true_diagonal_fisher(P3,n=1024)",
                "compute_step0_gradient_alignment(T1/T2_vs_P3)",
                "measure_noise_floor(P1..P4,eager_vs_sdpa)",
                "extract_p2_hidden_states(layer_stride=4,tokens=2048)",
                "compute_generic_perplexity(1M_tokens_disjoint_from_P2)",
            ],
            "lm_eval_commands": eval_cmds,
            "pilot_repro_rerun": (size == "S1"),
        }

    plan_path = out / "step0_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Step-0 baseline plan for {len(plan)} sizes to {plan_path}")

    if args.execute:
        for size in args.sizes:
            print(f"Executing Step-0 baseline for {size} ({MODELS[size].hf_id})...")
            res = run_step0_baseline_for_size(
                size=size,
                frozen_dir=args.frozen_dir,
                step0_root=args.step0_root,
                evals_root=args.evals_root,
                device=args.device,
            )
            print(f"  Completed {size}: noise_floors={res['noise_floors']}")


if __name__ == "__main__":
    main()
