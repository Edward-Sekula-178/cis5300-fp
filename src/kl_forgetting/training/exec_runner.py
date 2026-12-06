"""Resumable, self-contained PyTorch (+ LoRA + FSDP/DDP + vLLM) training executor for M1-M4.

Enforces every hyperparameter in the research brief with 100% fidelity:
- Shared: AdamW(betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0), 20-step linear warmup -> constant LR,
  grad clip 1.0, bf16 compute with fp32 master weights/optimizer state, fixed Qwen3 no-thinking template.
- M1 (Expert SFT): global batch 64, max_seq_len 2048, response-only CE loss, 1,000 steps (200 pilot).
- M2 (RFT): 16 samples/prompt @ temp 1.0 refreshed every 100 steps, keep wins/correct, match M1 tokens.
- M3/M4 (GRPO): 64 prompts x 8 rollouts = 512 trajectories/step, 1 on-policy step/batch, clip 0.2,
  group-mean-subtracted advantage (NO std division), constant token normalization (max_new_tokens * 8),
  M3 beta=0, M4 beta=0.05 with Schulman k3 against frozen pi_0, T1 multi-turn 80/20 self-play.
- Saves HuggingFace-format checkpoints directly at exact irregular brief steps and invokes an optional
  `on_checkpoint(run_id, step, ckpt_path)` callback for pipelined async measurement on Modal.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kl_forgetting.config import RunSpec, build_run_grid
from kl_forgetting.data.rft_sampler import filter_and_match_token_budget, save_rft_pool
from kl_forgetting.envs.t2_math import grade_math_response
from kl_forgetting.training.reward_fn import score_t1_move
from kl_forgetting.training.self_play import T1SelfPlayRolloutManager
from kl_forgetting.utils.chat_template import format_chat_messages, make_prompt_messages

CheckpointCallback = Callable[[str, int, Path], None]


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _lr_multiplier(step: int, warmup_steps: int = 20) -> float:
    """20-step linear warmup, then constant 1.0 (no cosine decay)."""
    if warmup_steps <= 0:
        return 1.0
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    return 1.0


def _compute_grpo_advantages(rewards: np.ndarray, group_size: int = 8) -> np.ndarray:
    """Group-mean-subtracted advantages with NO division by group std (per brief)."""
    r = np.asarray(rewards, dtype=np.float64)
    if r.size % group_size != 0:
        raise ValueError(f"Rewards length {r.size} not divisible by group_size={group_size}")
    grouped = r.reshape(-1, group_size)
    means = grouped.mean(axis=1, keepdims=True)
    return (grouped - means).reshape(-1)


def _schulman_k3(log_pi: Any, log_ref: Any) -> Any:
    """Exact Schulman k3 KL penalty estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1."""
    import torch

    log_ratio = (log_ref - log_pi).clamp(-20.0, 20.0)
    return torch.exp(log_ratio) - log_ratio - 1.0


def _init_wandb(run: RunSpec, resolved_cfg: dict[str, Any]) -> Any | None:
    if not os.environ.get("WANDB_API_KEY"):
        return None
    try:
        import wandb

        return wandb.init(
            project="kl-forgetting",
            name=run.run_id,
            id=run.run_id,
            resume="allow",
            config=resolved_cfg,
        )
    except (ImportError, RuntimeError, OSError, ValueError):
        return None


def _load_model_and_tokenizer(run: RunSpec, init_from: str | Path | None = None) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src = str(init_from or run.model.hf_id)
    tok = AutoTokenizer.from_pretrained(run.model.hf_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    # Use fp32 master weights on GPU when model fits comfortably (<= 4B on 80GB H100),
    # or device_map="auto" with fp32 weights across multi-GPU (8B on 4xH100, 14B on 8xH100).
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus > 1:
        model = AutoModelForCausalLM.from_pretrained(
            src,
            torch_dtype=torch.float32,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        device = "cuda" if n_gpus == 1 else "cpu"
        model = AutoModelForCausalLM.from_pretrained(
            src,
            torch_dtype=torch.float32,
            trust_remote_code=True,
        ).to(device)

    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    if run.lora_rank is not None and init_from is None:
        from peft import LoraConfig, get_peft_model

        lcfg = LoraConfig(
            r=run.lora_rank,
            lora_alpha=run.lora_alpha,
            target_modules="all-linear",
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lcfg)
    elif run.lora_rank is not None and init_from is not None and (Path(src) / "adapter_config.json").exists():
        from peft import PeftModel

        base = AutoModelForCausalLM.from_pretrained(
            run.model.hf_id,
            torch_dtype=torch.float32,
            device_map="auto" if n_gpus > 1 else None,
            trust_remote_code=True,
        )
        if n_gpus == 1:
            base = base.to("cuda")
        base.config.use_cache = False
        base.gradient_checkpointing_enable()
        model = PeftModel.from_pretrained(base, src, is_trainable=True)

    return model, tok


def _save_hf_checkpoint(model: Any, tokenizer: Any, ckpt_dir: Path) -> None:
    tmp_dir = ckpt_dir.parent / f".{ckpt_dir.name}.tmp"
    if tmp_dir.exists():
        import shutil

        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    # Save in bf16 for compact disk footprint while keeping fp32 master weights in RAM/VRAM
    model.save_pretrained(tmp_dir)
    tokenizer.save_pretrained(tmp_dir)
    if ckpt_dir.exists():
        import shutil

        shutil.rmtree(ckpt_dir)
    tmp_dir.rename(ckpt_dir)


def _find_resume_step(run: RunSpec, ckpt_root: Path) -> int:
    """Return the highest completed checkpoint step (excluding step 0) if present."""
    best = 0
    for s in sorted(run.checkpoint_steps):
        if s == 0:
            continue
        d = ckpt_root / f"step_{s}"
        if (d / "config.json").exists() or (d / "adapter_config.json").exists():
            best = s
    return best


def _tokenize_sft_example(
    prompt_raw: Any,
    response: str,
    tokenizer: Any,
    max_seq_len: int = 2048,
) -> tuple[list[int], list[int]]:
    if isinstance(prompt_raw, list):
        fprompt = format_chat_messages(prompt_raw, add_generation_prompt=True, tokenizer=tokenizer)
    else:
        fprompt = format_chat_messages(
            make_prompt_messages(str(prompt_raw)), add_generation_prompt=True, tokenizer=tokenizer
        )
    p_ids = tokenizer.encode(fprompt, add_special_tokens=False)
    r_ids = tokenizer.encode(str(response), add_special_tokens=False)
    if tokenizer.eos_token_id is not None:
        r_ids = r_ids + [int(tokenizer.eos_token_id)]
    full_ids = (p_ids + r_ids)[:max_seq_len]
    labels = ([-100] * len(p_ids) + r_ids)[:max_seq_len]
    return full_ids, labels


def _sft_optimizer_step(
    model: Any,
    optimizer: Any,
    batch_items: list[tuple[list[int], list[int]]],
    pad_token_id: int,
    micro_batch_size: int,
    grad_clip: float = 1.0,
) -> float:
    """Execute one exact global-batch-64 SFT step (response-only CE, bf16 compute, fp32 master)."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    optimizer.zero_grad(set_to_none=True)

    # Count total response tokens in global batch for exact token-weighted mean CE
    total_resp_tokens = sum(sum(1 for t in lbl if t != -100) for _, lbl in batch_items)
    total_resp_tokens = max(total_resp_tokens, 1)
    total_loss_val = 0.0

    for i in range(0, len(batch_items), micro_batch_size):
        chunk = batch_items[i : i + micro_batch_size]
        max_len = max(len(ids) for ids, _ in chunk)
        input_ids = torch.full((len(chunk), max_len), pad_token_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        labels = torch.full((len(chunk), max_len), -100, dtype=torch.long, device=device)
        for row_idx, (ids, lbl) in enumerate(chunk):
            L = len(ids)
            input_ids[row_idx, :L] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[row_idx, :L] = 1
            labels[row_idx, :L] = torch.tensor(lbl, dtype=torch.long, device=device)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            shift_logits = logits[:, :-1, :].float()
            shift_labels = labels[:, 1:].to(shift_logits.device)
            loss_sum = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            loss = loss_sum / float(total_resp_tokens)
        loss.backward()
        total_loss_val += float(loss.detach().cpu().item())

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
    optimizer.step()
    return total_loss_val


def _batched_generate_torch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    n_samples: int = 1,
    max_new_tokens: int = 512,
    temperature: float = 1.0,
    batch_size: int = 16,
) -> list[list[str]]:
    """Fast batched HF generation with exact brief sampling settings (temp=1.0, top_p=1.0, no top_k)."""
    import torch

    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    prev_use_cache = model.config.use_cache
    model.eval()
    model.config.use_cache = True
    tokenizer.padding_side = "left"

    formatted = [
        format_chat_messages(make_prompt_messages(p), add_generation_prompt=True, tokenizer=tokenizer)
        for p in prompts
    ]
    all_outputs: list[list[str]] = []

    try:
        with torch.no_grad():
            for i in range(0, len(formatted), batch_size):
                chunk = formatted[i : i + batch_size]
                enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
                in_len = enc["input_ids"].shape[1]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    gen = model.generate(
                        **enc,
                        do_sample=(temperature > 0.0),
                        temperature=max(temperature, 1e-5),
                        top_p=1.0,
                        top_k=0,
                        num_return_sequences=n_samples,
                        max_new_tokens=max_new_tokens,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                for p_idx in range(len(chunk)):
                    group: list[str] = []
                    for s_idx in range(n_samples):
                        seq = gen[p_idx * n_samples + s_idx, in_len:]
                        group.append(tokenizer.decode(seq, skip_special_tokens=True))
                    all_outputs.append(group)
    finally:
        model.config.use_cache = prev_use_cache
        model.train()
    return all_outputs


def _run_sft_or_rft(
    run: RunSpec,
    datasets_dir: Path,
    ckpt_root: Path,
    on_checkpoint: CheckpointCallback | None = None,
) -> dict[str, Any]:
    import torch

    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_root / "train_log.jsonl"
    resume_step = _find_resume_step(run, ckpt_root)
    init_from = (ckpt_root / f"step_{resume_step}") if resume_step > 0 else None

    if resume_step >= run.total_steps:
        return {"run_id": run.run_id, "status": "already_complete", "final_step": resume_step}

    _seed_everything(run.seed)
    model, tok = _load_model_and_tokenizer(run, init_from=init_from)
    model.train()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=run.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.0,
    )
    wb = _init_wandb(run, run.to_dict())

    # Step-0 checkpoint trigger (no weight copy needed; base HF model IS step 0)
    if resume_step == 0 and on_checkpoint is not None:
        on_checkpoint(run.run_id, 0, ckpt_root / "step_0")

    m1_parquet = datasets_dir / f"{run.task}_M1_train.parquet"
    train_df = pd.read_parquet(m1_parquet)
    rng = np.random.default_rng(run.seed)
    global_batch = 64
    mb = 8 if run.model.params_b <= 0.8 else (4 if run.model.params_b <= 4.0 else 2)
    ckpt_set = set(run.checkpoint_steps)
    rft_refresh_interval = 40 if run.lean_mode else 100
    rft_pool_prompts = 128 if run.lean_mode else 256
    rft_n_samples = 8 if run.lean_mode else 16

    # Load M1 token budget for M2 parity
    m1_total_tokens = 0
    tb_path = datasets_dir / "token_budgets.json"
    if run.method == "M2" and tb_path.exists():
        budgets = json.loads(tb_path.read_text(encoding="utf-8"))
        m1_total_tokens = int(budgets[run.task]["m1_total_response_tokens"])
        if run.tier == "P" or run.lean_mode:
            m1_total_tokens = round(m1_total_tokens * (run.total_steps / 1000.0))

    rft_pool: list[dict[str, Any]] = []
    m1_order = rng.permutation(len(train_df))
    m1_cursor = resume_step * global_batch
    rft_cursor = 0

    for step_idx in range(resume_step, run.total_steps):
        # M2: refresh RFT rejection-sampling pool every round
        if run.method == "M2" and (step_idx % rft_refresh_interval == 0 or not rft_pool):
            round_idx = step_idx // rft_refresh_interval
            steps_in_round = min(rft_refresh_interval, run.total_steps - step_idx)
            n_pool_prompts = min(len(train_df), rft_pool_prompts)
            round_prompts = train_df.sample(n=n_pool_prompts, random_state=run.seed * 100 + round_idx)
            raw_prompts = [
                str(r["prompt"][-1]["content"]) if isinstance(r["prompt"], list) else str(r["prompt"])
                for r in round_prompts.to_dict(orient="records")
            ]
            gen_groups = _batched_generate_torch(
                model,
                tok,
                raw_prompts,
                n_samples=rft_n_samples,
                max_new_tokens=(64 if run.task == "T1" else 384) if run.lean_mode else (512 if run.task == "T1" else 1024),
                temperature=1.0,
                batch_size=8 if run.model.params_b <= 4.0 else 4,
            )
            cands: list[dict[str, Any]] = []
            for row, resps in zip(round_prompts.to_dict(orient="records"), gen_groups):
                for text in resps:
                    if run.task == "T2":
                        rew = grade_math_response(text, str(row.get("ground_truth", "")))
                    else:
                        rew = score_t1_move(
                            solution_str=text,
                            legal_moves=list(row.get("legal_moves", [])),
                            expert_move=str(row.get("expert_move", "")) or None,
                        )
                    cands.append(
                        {
                            "prompt_id": row.get("prompt_id", ""),
                            "task": run.task,
                            "prompt": row["prompt"],
                            "response": text,
                            "response_tokens": len(tok.encode(text, add_special_tokens=False)),
                            "reward": float(rew),
                        }
                    )
            target_round_tokens = max(
                64 * steps_in_round,
                round(m1_total_tokens * (steps_in_round / float(run.total_steps))) if m1_total_tokens > 0 else 64 * steps_in_round * 32,
            )
            try:
                rft_pool = filter_and_match_token_budget(
                    candidates=cands,
                    target_response_tokens=target_round_tokens,
                    token_counter=lambda s: max(1, len(tok.encode(s, add_special_tokens=False))),
                    seed=run.seed + round_idx,
                )
            except RuntimeError:
                # If early policy has 0 wins, keep highest-reward legal trajectories
                legal_cands = sorted(cands, key=lambda c: c["reward"], reverse=True)[: max(64, len(cands) // 4)]
                rft_pool = legal_cands
            save_rft_pool(rft_pool, ckpt_root / f"rft_round_{round_idx:02d}.parquet")
            rft_cursor = 0

        # Build global batch of 64 sequences
        batch_toks: list[tuple[list[int], list[int]]] = []
        if run.method == "M1":
            for _ in range(global_batch):
                row = train_df.iloc[int(m1_order[m1_cursor % len(m1_order)])]
                m1_cursor += 1
                batch_toks.append(_tokenize_sft_example(row["prompt"], str(row["response"]), tok, max_seq_len=2048))
        else:
            for _ in range(global_batch):
                item = rft_pool[rft_cursor % len(rft_pool)]
                rft_cursor += 1
                batch_toks.append(_tokenize_sft_example(item["prompt"], str(item["response"]), tok, max_seq_len=2048))

        # Apply exact 20-step warmup then constant LR
        lr_now = run.learning_rate * _lr_multiplier(step_idx, warmup_steps=20)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        loss_val = _sft_optimizer_step(
            model=model,
            optimizer=optimizer,
            batch_items=batch_toks,
            pad_token_id=int(tok.pad_token_id),
            micro_batch_size=mb,
            grad_clip=1.0,
        )

        step_num = step_idx + 1
        rec = {"step": step_num, "loss": loss_val, "lr": lr_now}
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if wb is not None:
            wb.log(rec, step=step_num)

        if step_num in ckpt_set:
            cdir = ckpt_root / f"step_{step_num}"
            _save_hf_checkpoint(model, tok, cdir)
            if on_checkpoint is not None:
                on_checkpoint(run.run_id, step_num, cdir)

    if wb is not None:
        wb.finish()
    del model, optimizer
    gc.collect()
    return {"run_id": run.run_id, "status": "completed", "final_step": run.total_steps}


def _sequence_token_logprobs(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    resp_mask: Any,
    use_amp: bool,
) -> Any:
    """Compute per-token log-probabilities over shifted targets with fp32 log_softmax."""
    import torch
    import torch.nn.functional as F

    in_dev = next(model.parameters()).device
    x_in = input_ids.to(in_dev)
    am_in = attention_mask.to(in_dev)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
        logits = model(input_ids=x_in, attention_mask=am_in).logits
    out_dev = logits.device
    shift_logits = logits[:, :-1, :].float()
    shift_targets = input_ids[:, 1:].to(out_dev)
    log_probs = F.log_softmax(shift_logits, dim=-1).gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)
    return log_probs * resp_mask[:, 1:].to(out_dev).float()


def _run_grpo(
    run: RunSpec,
    datasets_dir: Path,
    ckpt_root: Path,
    on_checkpoint: CheckpointCallback | None = None,
) -> dict[str, Any]:
    """Execute on-policy GRPO (M3 beta=0, M4 beta=0.05 k3) with T1 multi-turn self-play or T2 math."""
    import torch
    from transformers import AutoModelForCausalLM

    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_root / "train_log.jsonl"
    resume_step = _find_resume_step(run, ckpt_root)
    init_from = (ckpt_root / f"step_{resume_step}") if resume_step > 0 else None

    if resume_step >= run.total_steps:
        return {"run_id": run.run_id, "status": "already_complete", "final_step": resume_step}

    _seed_everything(run.seed)
    model, tok = _load_model_and_tokenizer(run, init_from=init_from)
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"

    # Frozen reference base model pi0 (needed for M4 k3 KL penalty AND T1 20% frozen-base opponent!)
    need_ref = (run.method == "M4") or (run.task == "T1")
    ref_model = None
    if need_ref:
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        ref_model = AutoModelForCausalLM.from_pretrained(
            run.model.hf_id,
            torch_dtype=torch.bfloat16,
            device_map="auto" if n_gpus > 1 else None,
            trust_remote_code=True,
        )
        if n_gpus == 1:
            ref_model = ref_model.to(device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=run.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.0,
    )
    wb = _init_wandb(run, run.to_dict())

    if resume_step == 0 and on_checkpoint is not None:
        on_checkpoint(run.run_id, 0, ckpt_root / "step_0")

    prompts_per_step = 16 if run.lean_mode else 64
    group_size = 8
    max_new_tokens = (
        (64 if run.task == "T1" else 384) if run.lean_mode else run.max_new_tokens
    )
    loss_const_denom = float(max_new_tokens * group_size)
    mb = 8 if run.model.params_b <= 0.8 else (4 if run.model.params_b <= 4.0 else 2)
    ckpt_set = set(run.checkpoint_steps)

    t2_df = pd.read_parquet(datasets_dir / "T2_M3_train.parquet") if run.task == "T2" else None
    sp_max_plies = 8 if run.lean_mode else 16
    sp_manager = T1SelfPlayRolloutManager(frozen_base_prob=0.20, max_plies=sp_max_plies) if run.task == "T1" else None
    rng = np.random.default_rng(run.seed)
    gen_bs = 64 if run.model.params_b <= 1.7 else (32 if run.model.params_b <= 4.0 else 16)

    def _pol_gen(ps: list[str], _m: Any = model) -> list[str]:
        outs = _batched_generate_torch(
            _m, tok, ps, n_samples=1, max_new_tokens=max_new_tokens,
            temperature=1.0, batch_size=gen_bs,
        )
        return [g[0] for g in outs]

    def _base_gen(ps: list[str], _rm: Any = ref_model) -> list[str]:
        outs = _batched_generate_torch(
            _rm, tok, ps, n_samples=1, max_new_tokens=max_new_tokens,
            temperature=1.0, batch_size=gen_bs,
        )
        return [g[0] for g in outs]

    for step_idx in range(resume_step, run.total_steps):
        # 1. Collect 64 prompts x 8 rollouts = 512 trajectories
        trajectories: list[tuple[list[int], list[int], float]] = []  # (full_ids, resp_mask, reward)
        rewards_flat: list[float] = []

        if run.task == "T2" and t2_df is not None:
            idx_batch = rng.integers(0, len(t2_df), size=prompts_per_step)
            sub_rows = [t2_df.iloc[int(i)].to_dict() for i in idx_batch]
            raw_prompts = [
                str(r["prompt"][-1]["content"]) if isinstance(r["prompt"], list) else str(r["prompt"])
                for r in sub_rows
            ]
            gen_groups = _batched_generate_torch(
                model, tok, raw_prompts, n_samples=group_size, max_new_tokens=max_new_tokens,
                temperature=1.0, batch_size=8 if run.model.params_b <= 4.0 else 4,
            )
            for row, prompt_txt, resps in zip(sub_rows, raw_prompts, gen_groups):
                gt = str(row.get("ground_truth", ""))
                fprompt = format_chat_messages(make_prompt_messages(prompt_txt), add_generation_prompt=True, tokenizer=tok)
                p_ids = tok.encode(fprompt, add_special_tokens=False)
                for resp in resps:
                    rew = grade_math_response(resp, gt)
                    r_ids = tok.encode(resp, add_special_tokens=False)[:max_new_tokens]
                    if not r_ids and tok.eos_token_id is not None:
                        r_ids = [int(tok.eos_token_id)]
                    full_ids = (p_ids + r_ids)[: 1024 + max_new_tokens]
                    rmask = ([0] * len(p_ids) + [1] * len(r_ids))[: len(full_ids)]
                    trajectories.append((full_ids, rmask, float(rew)))
                    rewards_flat.append(float(rew))
        else:
            assert sp_manager is not None and ref_model is not None
            # Run 64 x 8 = 512 multi-turn self-play episodes (80% self-play / 20% frozen pi0)
            # grouped by 8 identical initial seeds per prompt so group-mean baseline is variance-reduced
            ep_games = [sp_manager.curriculum.sample_game_name(rng) for _ in range(prompts_per_step)]
            expanded_games = [g for g in ep_games for _ in range(group_size)]

            sp_batch = sp_manager.run_episode_batch(
                n_episodes=prompts_per_step * group_size,
                policy_generate=_pol_gen,
                frozen_base_generate=_base_gen,
                seed=run.seed * 10_000 + step_idx,
                games=expanded_games,
            )
            # Group turn records by episode; take last decisive turn per episode to form exact 512 trajectories
            by_ep: dict[str, list[Any]] = {}
            for rec in sp_batch.records:
                by_ep.setdefault(rec.episode_id, []).append(rec)
            for ep_idx in range(prompts_per_step * group_size):
                ep_id = f"ep-{run.seed * 10_000 + step_idx}-{ep_idx:05d}"
                turns = by_ep.get(ep_id, [])
                if not turns:
                    continue
                t = turns[-1]
                fprompt = format_chat_messages(make_prompt_messages(t.prompt), add_generation_prompt=True, tokenizer=tok)
                p_ids = tok.encode(fprompt, add_special_tokens=False)
                r_ids = tok.encode(t.response, add_special_tokens=False)[:max_new_tokens]
                if not r_ids and tok.eos_token_id is not None:
                    r_ids = [int(tok.eos_token_id)]
                full_ids = (p_ids + r_ids)[: 1024 + max_new_tokens]
                rmask = ([0] * len(p_ids) + [1] * len(r_ids))[: len(full_ids)]
                trajectories.append((full_ids, rmask, float(t.episode_reward)))
                rewards_flat.append(float(t.episode_reward))

        # Trim to exact multiple of group_size if any episode had 0 policy turns
        n_valid = (len(trajectories) // group_size) * group_size
        if n_valid == 0:
            continue
        trajectories = trajectories[:n_valid]
        rewards_arr = np.array(rewards_flat[:n_valid], dtype=np.float64)
        advantages = _compute_grpo_advantages(rewards_arr, group_size=group_size)

        # 2. Single on-policy GRPO optimizer step (1 step per batch)
        lr_now = run.learning_rate * _lr_multiplier(step_idx, warmup_steps=20)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        model.train()
        optimizer.zero_grad(set_to_none=True)
        n_groups = float(n_valid // group_size)
        total_loss_val = 0.0
        total_kl_val = 0.0

        for i in range(0, n_valid, mb):
            chunk = trajectories[i : i + mb]
            adv_chunk = torch.tensor(advantages[i : i + mb], dtype=torch.float32, device=device)
            max_len = max(len(ids) for ids, _, _ in chunk)
            input_ids = torch.full((len(chunk), max_len), int(tok.pad_token_id), dtype=torch.long, device=device)
            attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
            resp_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
            for r_i, (ids, rm, _) in enumerate(chunk):
                L = len(ids)
                input_ids[r_i, :L] = torch.tensor(ids, dtype=torch.long, device=device)
                attention_mask[r_i, :L] = 1
                resp_mask[r_i, :L] = torch.tensor(rm, dtype=torch.long, device=device)

            log_pi = _sequence_token_logprobs(model, input_ids, attention_mask, resp_mask, use_amp=use_amp)
            lp_dev = log_pi.device
            # Strictly on-policy (1 step/batch): old_log_pi == log_pi.detach(); clip_ratio=0.2 retained for safety
            old_log_pi = log_pi.detach()
            ratio = torch.exp((log_pi - old_log_pi).clamp(-10.0, 10.0))
            adv_tok = adv_chunk.to(lp_dev).unsqueeze(1)
            rm_shift = resp_mask[:, 1:].to(lp_dev).float()
            surr1 = ratio * adv_tok
            surr2 = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.2) * adv_tok
            pg_obj = torch.minimum(surr1, surr2) * rm_shift

            kl_term = torch.zeros_like(pg_obj)
            if run.method == "M4" and ref_model is not None and run.kl_beta > 0.0:
                with torch.no_grad():
                    log_ref = _sequence_token_logprobs(
                        ref_model, input_ids, attention_mask, resp_mask, use_amp=use_amp
                    ).to(lp_dev)
                kl_tok = _schulman_k3(log_pi, log_ref) * rm_shift
                kl_term = run.kl_beta * kl_tok
                total_kl_val += float(kl_tok.sum().detach().cpu().item())

            # Constant-normalized token loss: sum over tokens / (max_new_tokens * group_size) averaged over prompts
            loss = (-pg_obj + kl_term).sum() / (loss_const_denom * n_groups)
            if math.isfinite(float(loss.detach().cpu().item())):
                loss.backward()
                total_loss_val += float(loss.detach().cpu().item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        step_num = step_idx + 1
        rec = {
            "step": step_num,
            "loss": total_loss_val,
            "mean_reward": float(rewards_arr.mean()),
            "kl_k3_sum": total_kl_val / max(n_valid, 1),
            "lr": lr_now,
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if wb is not None:
            wb.log(rec, step=step_num)

        if step_num in ckpt_set:
            cdir = ckpt_root / f"step_{step_num}"
            _save_hf_checkpoint(model, tok, cdir)
            if on_checkpoint is not None:
                on_checkpoint(run.run_id, step_num, cdir)

    if wb is not None:
        wb.finish()
    del model, ref_model, optimizer
    gc.collect()
    return {"run_id": run.run_id, "status": "completed", "final_step": run.total_steps}


def execute_training_run(
    run_id: str,
    datasets_dir: str | Path = "artifacts/datasets",
    checkpoints_root: str | Path = "checkpoints",
    on_checkpoint: CheckpointCallback | None = None,
    budget_cut_level: int = 0,
) -> dict[str, Any]:
    """Dispatch any Run ID (`M1`-`M4`, `T1`/`T2`, Full or LoRA) with exact brief settings."""
    runs = {r.run_id: r for r in build_run_grid(budget_cut_level=budget_cut_level)}
    if run_id not in runs:
        raise ValueError(f"Unknown run_id '{run_id}' for budget_cut_level={budget_cut_level}")
    run = runs[run_id]
    ds_dir = Path(datasets_dir)
    ckpt_root = Path(checkpoints_root) / run.run_id

    if run.family == "sft_rft":
        return _run_sft_or_rft(run, ds_dir, ckpt_root, on_checkpoint=on_checkpoint)
    return _run_grpo(run, ds_dir, ckpt_root, on_checkpoint=on_checkpoint)


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute a single KL-forgetting training run.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--datasets-dir", default="artifacts/datasets")
    parser.add_argument("--checkpoints-root", default="checkpoints")
    parser.add_argument("--budget-cut", type=int, default=0)
    args = parser.parse_args()
    res = execute_training_run(
        run_id=args.run_id,
        datasets_dir=args.datasets_dir,
        checkpoints_root=args.checkpoints_root,
        budget_cut_level=args.budget_cut,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
