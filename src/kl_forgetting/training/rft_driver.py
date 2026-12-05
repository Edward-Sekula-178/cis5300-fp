"""Iterative M2 Rejection-Sampling Fine-Tuning (RFT) driver with 100-step pool refresh.

Brief specification:
- Sample 16 responses per prompt at temperature=1.0, enable_thinking=False from the current policy.
- Keep winners (T1) or exact-match correct answers (T2).
- Refresh the RFT pool every 100 optimizer steps.
- Match M1's exact response-token budget for every 100-step segment.
- Save checkpoints at exact brief steps (0, 20, 50, 100, 200, 400, 600, 800, 1000).
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from kl_forgetting.config import RunSpec, build_run_grid
from kl_forgetting.data.rft_sampler import filter_and_match_token_budget, save_rft_pool
from kl_forgetting.envs.t2_math import grade_math_response
from kl_forgetting.training.reward_fn import score_t1_move
from kl_forgetting.utils.chat_template import format_chat_messages, make_prompt_messages


@dataclass(frozen=True)
class RFTRoundPlan:
    round_index: int
    start_step: int
    end_step: int
    steps_in_round: int
    warmup_steps: int
    checkpoint_steps_in_round: tuple[int, ...]
    target_response_tokens: int


def build_rft_round_schedule(
    run: RunSpec,
    m1_total_response_tokens: int,
    refresh_every_steps: int = 100,
) -> list[RFTRoundPlan]:
    """Partition an M2 run into exact 100-step RFT refresh rounds with matched token budgets."""
    if run.method != "M2":
        raise ValueError(f"Expected M2 run for RFT schedule, got {run.run_id} ({run.method})")

    total_steps = run.total_steps
    n_rounds = max(1, (total_steps + refresh_every_steps - 1) // refresh_every_steps)
    tokens_per_step = max(1.0, float(m1_total_response_tokens) / float(total_steps))

    rounds: list[RFTRoundPlan] = []
    for r_idx in range(n_rounds):
        start = r_idx * refresh_every_steps
        end = min(total_steps, (r_idx + 1) * refresh_every_steps)
        steps_in_round = end - start
        warmup = 20 if r_idx == 0 else 0
        ckpts = tuple(s for s in run.checkpoint_steps if start < s <= end)
        rounds.append(
            RFTRoundPlan(
                round_index=r_idx,
                start_step=start,
                end_step=end,
                steps_in_round=steps_in_round,
                warmup_steps=warmup,
                checkpoint_steps_in_round=ckpts,
                target_response_tokens=round(tokens_per_step * steps_in_round),
            )
        )
    return rounds


def _sample_candidates_vllm(
    model_path: str,
    prompts_df: pd.DataFrame,
    samples_per_prompt: int,
    max_new_tokens: int,
    temperature: float,
    seed: int,
    tensor_parallel_size: int = 1,
) -> list[dict[str, Any]]:
    """Sample `samples_per_prompt` candidates per prompt using vLLM with thinking disabled."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model_path)
    formatted_prompts: list[str] = []
    meta_rows: list[dict[str, Any]] = []
    for row in prompts_df.to_dict(orient="records"):
        raw_prompt = row["prompt"]
        if isinstance(raw_prompt, list):
            text_prompt = format_chat_messages(raw_prompt, add_generation_prompt=True, tokenizer=tok)
        else:
            text_prompt = format_chat_messages(
                make_prompt_messages(str(raw_prompt)),
                add_generation_prompt=True,
                tokenizer=tok,
            )
        formatted_prompts.append(text_prompt)
        meta_rows.append(row)

    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=0.80,
    )
    sp = SamplingParams(
        n=samples_per_prompt,
        temperature=temperature,
        top_p=1.0,
        top_k=-1,
        max_tokens=max_new_tokens,
        seed=seed,
    )
    outputs = llm.generate(formatted_prompts, sp)

    candidates: list[dict[str, Any]] = []
    for row, out in zip(meta_rows, outputs):
        task = str(row.get("task", "T1"))
        for cand in out.outputs:
            text = cand.text
            if task == "T2":
                gt = str(row.get("ground_truth", ""))
                rew = grade_math_response(text, gt)
            else:
                rew = score_t1_move(
                    solution_str=text,
                    legal_moves=list(row.get("legal_moves", [])),
                    expert_move=str(row.get("expert_move", "")) or None,
                )
            candidates.append(
                {
                    "prompt_id": row.get("prompt_id", ""),
                    "task": task,
                    "prompt": row["prompt"],
                    "response": text,
                    "response_tokens": len(cand.token_ids),
                    "reward": float(rew),
                }
            )
    return candidates


def run_rft_loop(
    run: RunSpec,
    base_verl_config_path: str | Path,
    prompt_pool_parquet: str | Path,
    token_budgets_path: str | Path,
    n_gpus_per_node: int = 8,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Execute (or dry-run plan) the iterative 100-step RFT sampling + verl SFT loop."""
    base_cfg = yaml.safe_load(Path(base_verl_config_path).read_text(encoding="utf-8"))
    budgets = json.loads(Path(token_budgets_path).read_text(encoding="utf-8"))
    m1_tokens = int(budgets[run.task]["m1_total_response_tokens"])
    if run.tier == "P":
        # Scale target tokens proportionally for 200-step pilot
        m1_tokens = round(m1_tokens * (run.total_steps / 1000.0))

    schedule = build_rft_round_schedule(run, m1_total_response_tokens=m1_tokens)
    ckpt_root = Path(base_cfg["trainer"]["default_local_dir"])
    work_dir = ckpt_root / "rft_rounds"
    work_dir.mkdir(parents=True, exist_ok=True)

    round_logs: list[dict[str, Any]] = []
    current_model_path = run.model.hf_id
    prompts_df = pd.read_parquet(prompt_pool_parquet) if Path(prompt_pool_parquet).exists() else pd.DataFrame()

    for rnd in schedule:
        round_dir = work_dir / f"round_{rnd.round_index:02d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        pool_path = round_dir / "rft_pool.parquet"
        round_cfg_path = round_dir / "verl_sft_round.yaml"

        rcfg = copy.deepcopy(base_cfg)
        rcfg["model"]["partial_pretrain"] = current_model_path
        rcfg["data"]["train_files"] = str(pool_path)
        rcfg["trainer"]["total_training_steps"] = rnd.steps_in_round
        rcfg["trainer"]["default_local_dir"] = str(round_dir / "checkpoints")
        rcfg["trainer"]["experiment_name"] = f"{run.run_id}-r{rnd.round_index:02d}"
        rcfg["optim"]["warmup_steps_ratio"] = float(rnd.warmup_steps) / float(max(rnd.steps_in_round, 1))
        rcfg["rft_round"] = {
            "round_index": rnd.round_index,
            "global_start_step": rnd.start_step,
            "global_end_step": rnd.end_step,
            "target_response_tokens": rnd.target_response_tokens,
            "global_checkpoint_steps": list(rnd.checkpoint_steps_in_round),
        }
        round_cfg_path.write_text(yaml.safe_dump(rcfg, sort_keys=False), encoding="utf-8")

        cmd = [
            "torchrun",
            f"--nproc_per_node={n_gpus_per_node}",
            "-m",
            "verl.trainer.fsdp_sft_trainer",
            f"--config-path={round_cfg_path.parent.resolve()}",
            f"--config-name={round_cfg_path.stem}",
        ]

        if not dry_run:
            # Draw 64 * steps_in_round prompts (or slice deterministically) for this round
            slice_size = min(len(prompts_df), 64 * rnd.steps_in_round)
            round_prompts = prompts_df.sample(
                n=slice_size, random_state=run.seed * 100 + rnd.round_index
            )
            tp = 1 if run.model.params_b <= 4.0 else (2 if run.model.params_b <= 8.0 else 4)
            cands = _sample_candidates_vllm(
                model_path=current_model_path,
                prompts_df=round_prompts,
                samples_per_prompt=16,
                max_new_tokens=512 if run.task == "T1" else 1024,
                temperature=1.0,
                seed=run.seed * 1000 + rnd.round_index,
                tensor_parallel_size=tp,
            )
            matched = filter_and_match_token_budget(
                candidates=cands,
                target_response_tokens=rnd.target_response_tokens,
                token_counter=lambda s: max(1, len(s.split())),
                seed=run.seed + rnd.round_index,
            )
            save_rft_pool(matched, pool_path)
            subprocess.run(cmd, check=True)
            current_model_path = str(round_dir / "checkpoints" / f"global_step_{rnd.steps_in_round}")
        else:
            current_model_path = str(round_dir / "checkpoints" / f"global_step_{rnd.steps_in_round}")

        round_logs.append(
            {
                "round_index": rnd.round_index,
                "start_step": rnd.start_step,
                "end_step": rnd.end_step,
                "target_response_tokens": rnd.target_response_tokens,
                "config_path": str(round_cfg_path),
                "command": " ".join(cmd),
            }
        )

    (work_dir / "rft_schedule.json").write_text(
        json.dumps(round_logs, indent=2) + "\n", encoding="utf-8"
    )
    return round_logs


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute M2 iterative 100-step RFT training loop.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", required=True, help="Resolved verl YAML config for this M2 run.")
    parser.add_argument("--prompt-pool", default="artifacts/datasets/T1_M1_train.parquet")
    parser.add_argument("--token-budgets", default="artifacts/datasets/token_budgets.json")
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    runs = {r.run_id: r for r in build_run_grid()}
    if args.run_id not in runs:
        raise SystemExit(f"Unknown run_id: {args.run_id}")
    logs = run_rft_loop(
        run=runs[args.run_id],
        base_verl_config_path=args.config,
        prompt_pool_parquet=args.prompt_pool,
        token_budgets_path=args.token_budgets,
        n_gpus_per_node=args.gpus_per_node,
        dry_run=args.dry_run,
    )
    print(f"Completed RFT schedule for {args.run_id}: {len(logs)} rounds (dry_run={args.dry_run})")


if __name__ == "__main__":
    main()
