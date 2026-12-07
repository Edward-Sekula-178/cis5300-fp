"""Executable GPU measurement engine for Step-0 baselines and per-checkpoint evaluations.

Designed for high-throughput parallel execution on Modal / SLURM GPUs:
- Strict GPU memory phasing (vLLM sampling -> cleanup -> PyTorch scoring -> cleanup -> lm-eval).
- Single vLLM engine reuse across all probes per checkpoint/size.
- Atomic parallel-safe Parquet shard output (`metrics_shard_dir`, `per_prompt_shard_dir`).
- Full resumability (skips completed Step-0 artifacts or existing checkpoint shards).
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kl_forgetting.config import MODELS, RunSpec, SizeCode
from kl_forgetting.envs.t2_math import grade_math_response
from kl_forgetting.measurement.fisher import (
    estimate_true_diagonal_fisher_torch,
    gradient_alignment_cosine,
)
from kl_forgetting.measurement.forgetting import (
    collect_lm_eval_scores,
    compute_forgetting_metrics,
    compute_generic_perplexity_torch,
    extract_p3_answer,
    run_lm_eval_suite,
)
from kl_forgetting.measurement.kl import (
    aggregate_per_prompt_kl,
    answer_level_kl_and_tv,
    compute_sequence_kl_records,
    full_vocab_kl_and_entropy_torch,
    measure_noise_floor_torch,
)
from kl_forgetting.measurement.representations import (
    cka_every_nth_layer,
    extract_p2_hidden_states_torch,
    train_and_eval_linear_probe,
)
from kl_forgetting.measurement.runner import (
    append_metrics_parquet,
    build_measurement_plan,
    make_metric_row,
    write_metric_shard,
)
from kl_forgetting.measurement.weights import compute_matrix_delta_metrics, reconstruct_lora_delta
from kl_forgetting.utils.chat_template import format_chat_messages, make_prompt_messages


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _free_gpu(*objs: Any) -> None:
    """Release PyTorch/vLLM objects and reclaim CUDA VRAM cleanly between phases."""
    try:
        import torch

        for obj in objs:
            if isinstance(obj, torch.nn.Module):
                try:
                    obj.to("cpu")
                except RuntimeError:
                    pass
    except ImportError:
        pass
    for obj in objs:
        del obj
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass


def _destroy_vllm(llm: Any) -> None:
    """Cleanly tear down a vLLM engine and its Ray/NCCL/CUDA resources."""
    if llm is None:
        return
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel

        destroy_model_parallel()
    except (ImportError, RuntimeError, AttributeError):
        pass
    try:
        if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "engine_core"):
            llm.llm_engine.engine_core.shutdown()
    except (RuntimeError, AttributeError, OSError):
        pass
    _free_gpu(llm)
    import time

    time.sleep(2.0)


def _append_per_prompt_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        old = pd.read_parquet(out)
        combined = pd.concat([old, df], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["checkpoint_id", "probe", "direction", "prompt_id", "sample_index"],
            keep="last",
        )
    else:
        combined = df
    tmp = out.with_suffix(".parquet.tmp")
    combined.to_parquet(tmp, index=False)
    tmp.replace(out)
    return out


def _write_per_prompt_shard(frames: list[pd.DataFrame], shard_dir: str | Path, checkpoint_id: str) -> Path | None:
    if not frames:
        return None
    out_dir = Path(shard_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    combined = pd.concat(frames, ignore_index=True)
    shard_path = out_dir / f"{checkpoint_id}.parquet"
    tmp_path = out_dir / f".{checkpoint_id}.parquet.tmp"
    combined.to_parquet(tmp_path, index=False)
    tmp_path.replace(shard_path)
    return shard_path


def _create_vllm_engine(model_path: str, tensor_parallel_size: int = 1) -> Any | None:
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ.pop("VLLM_ENABLE_V1_MULTIPROCESSING", None)
    try:
        from vllm import LLM

        return LLM(
            model=model_path,
            dtype="bfloat16",
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=0.75,
            enforce_eager=True,
            max_model_len=8192,
            trust_remote_code=True,
        )
    except (ImportError, RuntimeError, ValueError) as exc:
        print(f"[WARN] vLLM initialization failed ({exc}); falling back to batched PyTorch generation.")
        return None


def _truncate_prompt_text(text: str, tokenizer: Any, max_tokens: int) -> str:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    return tokenizer.decode(ids[:max_tokens], skip_special_tokens=False)


def _sample_responses_batch(
    model_path: str,
    prompts: list[str],
    n_samples: int,
    max_new_tokens: int = 512,
    temperature: float = 1.0,
    seed: int = 0,
    tensor_parallel_size: int = 1,
    llm: Any | None = None,
    tokenizer: Any | None = None,
    max_model_len: int = 8192,
) -> list[list[str]]:
    """Sample `n_samples` responses per prompt at temperature=1.0, top_p=1.0, no truncation."""
    from transformers import AutoTokenizer

    tok = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(model_path)
    max_prompt_tokens = max(256, max_model_len - max_new_tokens - 64)
    formatted = [
        _truncate_prompt_text(
            format_chat_messages(make_prompt_messages(p), add_generation_prompt=True, tokenizer=tok),
            tok,
            max_prompt_tokens,
        )
        for p in prompts
    ]

    if llm is not None:
        from vllm import SamplingParams

        sp = SamplingParams(
            n=n_samples,
            temperature=temperature,
            top_p=1.0,
            top_k=-1,
            max_tokens=max_new_tokens,
            seed=seed,
        )
        outs = llm.generate(formatted, sp)
        return [[c.text for c in o.outputs] for o in outs]

    # Single-use vLLM or PyTorch fallback
    temp_llm = _create_vllm_engine(model_path, tensor_parallel_size=tensor_parallel_size)
    if temp_llm is not None:
        try:
            return _sample_responses_batch(
                model_path=model_path,
                prompts=prompts,
                n_samples=n_samples,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                seed=seed,
                tensor_parallel_size=tensor_parallel_size,
                llm=temp_llm,
                tokenizer=tok,
            )
        finally:
            _destroy_vllm(temp_llm)

    import torch
    from transformers import AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(device).eval()
    torch.manual_seed(seed)
    results: list[list[str]] = []
    try:
        for fprompt in formatted:
            enc = tok(fprompt, return_tensors="pt").to(device)
            plen = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    do_sample=True,
                    temperature=temperature,
                    top_p=1.0,
                    top_k=0,
                    num_return_sequences=n_samples,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tok.eos_token_id,
                )
            results.append([tok.decode(seq[plen:], skip_special_tokens=True) for seq in gen])
    finally:
        _free_gpu(model)
    return results


def _materialize_hf_model_path(checkpoint_path: str | Path, base_hf_id: str) -> tuple[str, Path | None]:
    """If checkpoint_path is a LoRA adapter directory, merge it into a temp HF model dir."""
    ckpt_dir = Path(checkpoint_path)
    if (ckpt_dir / "adapter_config.json").exists():
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tmp_dir = Path(tempfile.mkdtemp(prefix="klf_merged_lora_"))
        base = AutoModelForCausalLM.from_pretrained(base_hf_id, torch_dtype=torch.bfloat16)
        merged = PeftModel.from_pretrained(base, str(ckpt_dir)).merge_and_unload()
        merged.save_pretrained(tmp_dir)
        AutoTokenizer.from_pretrained(base_hf_id).save_pretrained(tmp_dir)
        _free_gpu(merged, base)
        return str(tmp_dir), tmp_dir
    return str(checkpoint_path), None


def _compute_full_vocab_kl_on_samples(
    model_pi: Any,
    model_pi0: Any,
    tokenizer: Any,
    prompt_items: list[dict[str, Any]],
    responses_per_prompt: list[list[str]],
    checkpoint_id: str,
    probe: str,
    direction: str,
    device: str = "cuda",
) -> pd.DataFrame:
    """Compute exact full-vocabulary fp32 KL(p || q) over generated response tokens.

    - direction == 'forward': p = pi, q = pi0 (responses drawn from pi)
    - direction == 'reverse': p = pi0, q = pi (responses drawn from pi0)
    """
    import torch

    prompt_ids: list[str] = []
    sample_indices: list[int] = []
    kl_list: list[np.ndarray] = []
    h_pi_list: list[np.ndarray] = []
    h_pi0_list: list[np.ndarray] = []

    with torch.no_grad():
        for item, resps in zip(prompt_items, responses_per_prompt):
            fprompt = format_chat_messages(
                make_prompt_messages(str(item["prompt"])),
                add_generation_prompt=True,
                tokenizer=tokenizer,
            )
            p_ids = tokenizer.encode(fprompt, add_special_tokens=False)[: 8192 - 512 - 64]
            p_len = len(p_ids)
            for s_idx, resp in enumerate(resps):
                r_ids = tokenizer.encode(resp, add_special_tokens=False)
                if not r_ids:
                    continue
                dev_pi = next(model_pi.parameters()).device
                dev_pi0 = next(model_pi0.parameters()).device
                full_ids_pi = torch.tensor(p_ids + r_ids, dtype=torch.long, device=dev_pi).unsqueeze(0)
                full_ids_pi0 = full_ids_pi.to(dev_pi0)
                logits_pi = model_pi(input_ids=full_ids_pi).logits[0, p_len - 1 : -1, :]
                logits_pi0 = model_pi0(input_ids=full_ids_pi0).logits[0, p_len - 1 : -1, :]

                if direction == "forward":
                    kl_t, h_pi_t, h_pi0_t = full_vocab_kl_and_entropy_torch(logits_pi, logits_pi0)
                else:
                    kl_t, h_pi0_t, h_pi_t = full_vocab_kl_and_entropy_torch(logits_pi0, logits_pi)

                prompt_ids.append(str(item["prompt_id"]))
                sample_indices.append(s_idx)
                kl_list.append(kl_t.cpu().numpy())
                h_pi_list.append(h_pi_t.cpu().numpy())
                h_pi0_list.append(h_pi0_t.cpu().numpy())

    return compute_sequence_kl_records(
        checkpoint_id=checkpoint_id,
        probe=probe,
        prompt_ids=prompt_ids,
        sample_indices=sample_indices,
        token_kl_list=kl_list,
        token_entropy_pi_list=h_pi_list,
        token_entropy_pi0_list=h_pi0_list,
        direction=direction,
    )


def _compute_teacher_forced_p2_kl(
    model_pi: Any,
    model_pi0: Any,
    p2_items: list[dict[str, Any]],
    checkpoint_id: str,
    device: str = "cuda",
) -> pd.DataFrame:
    """Compute exact full-vocabulary fp32 KL(pi0 || pi) teacher-forced at every position of P2."""
    import torch

    prompt_ids: list[str] = []
    sample_indices: list[int] = []
    kl_list: list[np.ndarray] = []
    h_pi_list: list[np.ndarray] = []
    h_pi0_list: list[np.ndarray] = []

    with torch.no_grad():
        for item in p2_items:
            dev_pi = next(model_pi.parameters()).device
            dev_pi0 = next(model_pi0.parameters()).device
            ids_pi = torch.tensor(item["token_ids"], dtype=torch.long, device=dev_pi).unsqueeze(0)
            ids_pi0 = ids_pi.to(dev_pi0)
            logits_pi = model_pi(input_ids=ids_pi).logits[0, :-1, :]
            logits_pi0 = model_pi0(input_ids=ids_pi0).logits[0, :-1, :]
            kl_t, h_pi0_t, h_pi_t = full_vocab_kl_and_entropy_torch(logits_pi0, logits_pi)

            prompt_ids.append(str(item["prompt_id"]))
            sample_indices.append(0)
            kl_list.append(kl_t.cpu().numpy())
            h_pi_list.append(h_pi_t.cpu().numpy())
            h_pi0_list.append(h_pi0_t.cpu().numpy())

    return compute_sequence_kl_records(
        checkpoint_id=checkpoint_id,
        probe="P2",
        prompt_ids=prompt_ids,
        sample_indices=sample_indices,
        token_kl_list=kl_list,
        token_entropy_pi_list=h_pi_list,
        token_entropy_pi0_list=h_pi0_list,
        direction="teacher_forced",
    )


def _mean_nll_gradient_torch(
    model: Any,
    sequences: list[tuple[Any, Any]],
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    """Compute mean NLL gradient per parameter over a list of (input_ids, mask) tensors."""
    import torch
    import torch.nn.functional as F

    model.eval()
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    accum_device = "cpu" if total_params > 5_000_000_000 else device
    accum = {
        name: torch.zeros(p.shape, dtype=torch.float32, device=accum_device)
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    for inp, mask in sequences:
        model.zero_grad(set_to_none=True)
        x = inp.to(device).unsqueeze(0) if inp.ndim == 1 else inp.to(device)
        m = mask.to(device).unsqueeze(0) if mask.ndim == 1 else mask.to(device)
        logits = model(input_ids=x).logits[:, :-1, :].float()
        targets = x[:, 1:]
        tm = m[:, 1:].float()
        lp = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        loss = -(lp * tm).sum() / tm.sum().clamp_min(1.0)
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                g = p.grad.detach().float()
                if accum_device == "cpu":
                    accum[name].add_(g.cpu())
                else:
                    accum[name].add_(g)
    n = float(max(len(sequences), 1))
    return {name: (g / n).cpu().numpy() for name, g in accum.items()}


def _load_weight_dict_with_lora(
    checkpoint_path: str | Path,
    base_weights: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Load checkpoint parameters on CPU (merging LoRA deltas if adapter_config.json is present)."""
    import torch
    from transformers import AutoModelForCausalLM

    ckpt_dir = Path(checkpoint_path)
    adapter_cfg_path = ckpt_dir / "adapter_config.json"
    if adapter_cfg_path.exists():
        from safetensors.torch import load_file

        acfg = _load_json(adapter_cfg_path)
        alpha = float(acfg.get("lora_alpha", 32.0))
        st_path = ckpt_dir / "adapter_model.safetensors"
        adapter_sd = load_file(str(st_path)) if st_path.exists() else torch.load(
            ckpt_dir / "adapter_model.bin", map_location="cpu"
        )
        merged = {k: np.array(v, copy=True) for k, v in base_weights.items()}
        for k in list(adapter_sd.keys()):
            if "lora_A" not in k:
                continue
            b_key = k.replace("lora_A", "lora_B")
            if b_key not in adapter_sd:
                continue
            base_key = (
                k.replace("base_model.model.", "")
                .replace(".lora_A.default.weight", ".weight")
                .replace(".lora_A.weight", ".weight")
            )
            if base_key in merged:
                delta = reconstruct_lora_delta(
                    adapter_sd[k].float().cpu().numpy(),
                    adapter_sd[b_key].float().cpu().numpy(),
                    alpha=alpha,
                )
                merged[base_key] = merged[base_key] + delta
        return merged

    model = AutoModelForCausalLM.from_pretrained(str(checkpoint_path), torch_dtype=torch.float32)
    weights = {name: p.detach().cpu().numpy() for name, p in model.named_parameters()}
    del model
    gc.collect()
    return weights


def _build_token_seqs_from_responses(
    items: list[dict[str, Any]],
    responses_per_prompt: list[list[str]],
    tokenizer: Any,
    limit: int = 1024,
    max_len: int = 1024,
) -> list[tuple[Any, Any]]:
    import torch

    seqs: list[tuple[Any, Any]] = []
    for it, resps in zip(items, responses_per_prompt):
        fp = format_chat_messages(
            make_prompt_messages(str(it["prompt"])), add_generation_prompt=True, tokenizer=tokenizer
        )
        p_ids = tokenizer.encode(fp, add_special_tokens=False)
        for r in resps:
            r_ids = tokenizer.encode(r, add_special_tokens=False)
            if r_ids:
                max_p = max(64, max_len - min(len(r_ids), max_len // 2))
                p_trim = p_ids[:max_p]
                r_trim = r_ids[: max_len - len(p_trim)]
                if not r_trim:
                    continue
                full = torch.tensor(p_trim + r_trim, dtype=torch.long)
                mask = torch.tensor([0] * len(p_trim) + [1] * len(r_trim), dtype=torch.long)
                seqs.append((full, mask))
            if len(seqs) >= limit:
                return seqs
    return seqs


def run_step0_baseline_for_size(
    size: SizeCode,
    frozen_dir: str | Path = "artifacts/frozen",
    step0_root: str | Path = "artifacts/step0",
    evals_root: str | Path = "evals",
    datasets_dir: str | Path = "artifacts/datasets",
    device: str = "cuda",
    on_phase_done: Callable[[str], None] | None = None,
    lean_mode: bool = False,
) -> dict[str, Any]:
    """Execute all Step-0 base-model measurements for `size` with clean GPU memory phasing."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = MODELS[size]
    fdir = Path(frozen_dir)
    out = Path(step0_root) / size
    out.mkdir(parents=True, exist_ok=True)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    tp = min(n_gpus, 1 if spec.params_b <= 8.0 else 2)
    tok = AutoTokenizer.from_pretrained(spec.hf_id)

    # ------------------------------------------------------------------
    # PHASE A: Single vLLM load for all reverse-KL (4x), answer-KL (16x),
    # and P2 true-Fisher (1,024 samples) responses.
    # ------------------------------------------------------------------
    needed_vllm_jobs: list[tuple[str, Path, int, int, int]] = []
    for probe_name, fname in [
        ("P1_T1", "P1_T1.json"),
        ("P1_T2", "P1_T2.json"),
        ("P3", "P3.json"),
        ("P4", "P4.json"),
    ]:
        pfile = fdir / fname
        if not pfile.exists():
            continue
        rev_path = out / f"reverse_samples_{probe_name}.json"
        if not rev_path.exists():
            needed_vllm_jobs.append((str(pfile), rev_path, 4, 512, 100))
        if probe_name in ("P1_T1", "P1_T2", "P3"):
            ans_path = out / f"answer_samples_{probe_name}.json"
            if not ans_path.exists():
                needed_vllm_jobs.append((str(pfile), ans_path, 16, 512, 200))

    p2_fisher_samples_path = out / "fisher_samples_P2.json"
    need_p2_fisher_samples = (fdir / "P2.json").exists() and not p2_fisher_samples_path.exists()

    if needed_vllm_jobs or need_p2_fisher_samples:
        llm = _create_vllm_engine(spec.hf_id, tensor_parallel_size=tp)
        try:
            for pfile_str, dest_path, n_samp, max_tok, seed in needed_vllm_jobs:
                items = _load_json(Path(pfile_str))
                prompts = [str(it["prompt"]) for it in items]
                resps = _sample_responses_batch(
                    spec.hf_id,
                    prompts,
                    n_samples=n_samp,
                    max_new_tokens=max_tok,
                    temperature=1.0,
                    seed=seed,
                    tensor_parallel_size=tp,
                    llm=llm,
                    tokenizer=tok,
                )
                dest_path.write_text(json.dumps(resps), encoding="utf-8")

            if need_p2_fisher_samples:
                # Sample 2 continuations per 512 P2 prefix = 1,024 true-Fisher sequences from pi0
                p2_items = _load_json(fdir / "P2.json")
                p2_prefixes = [tok.decode(it["token_ids"][:128], skip_special_tokens=True) for it in p2_items]
                if llm is not None:
                    from vllm import SamplingParams

                    sp = SamplingParams(n=2, temperature=1.0, top_p=1.0, top_k=-1, max_tokens=256, seed=300)
                    outs = llm.generate(p2_prefixes, sp)
                    p2_conts = [[c.text for c in o.outputs] for o in outs]
                else:
                    p2_conts = _sample_responses_batch(
                        spec.hf_id, p2_prefixes, n_samples=2, max_new_tokens=256, temperature=1.0, seed=300
                    )
                p2_fisher_samples_path.write_text(json.dumps(p2_conts), encoding="utf-8")
        finally:
            _destroy_vllm(llm)
        if on_phase_done is not None:
            on_phase_done("phase_a_vllm_samples")

    # ------------------------------------------------------------------
    # PHASE B: Noise floors across P1..P4 (clean GPU VRAM, loads eager+sdpa)
    # ------------------------------------------------------------------
    nf_path = out / "noise_floors.json"
    noise_floors: dict[str, float] = _load_json(nf_path) if nf_path.exists() else {}
    if not noise_floors:
        if (fdir / "P2.json").exists():
            p2_items = _load_json(fdir / "P2.json")
            p2_tensors = [torch.tensor(it["token_ids"], dtype=torch.long) for it in p2_items[:32]]
            noise_floors["P2"] = measure_noise_floor_torch(spec.hf_id, [p2_tensors], device=device)
        for pcode, fname, rname in [
            ("P1", "P1_T1.json", "reverse_samples_P1_T1.json"),
            ("P3", "P3.json", "reverse_samples_P3.json"),
            ("P4", "P4.json", "reverse_samples_P4.json"),
        ]:
            if (fdir / fname).exists() and (out / rname).exists():
                items = _load_json(fdir / fname)[:16]
                resps = _load_json(out / rname)[:16]
                seqs = _build_token_seqs_from_responses(items, resps, tok, limit=16)
                if seqs:
                    # Pad/truncate to uniform length 256 for batch_size_a=1 vs batch_size_b=8
                    uniform = []
                    for full, _ in seqs:
                        if full.numel() >= 128:
                            uniform.append(full[:128])
                    if len(uniform) >= 8:
                        noise_floors[pcode] = measure_noise_floor_torch(
                            spec.hf_id, [uniform], batch_size_a=1, batch_size_b=8, device=device
                        )
        nf_path.write_text(json.dumps(noise_floors, indent=2) + "\n", encoding="utf-8")
        _free_gpu()
        if on_phase_done is not None:
            on_phase_done("phase_b_noise_floors")

    # ------------------------------------------------------------------
    # PHASE C: PyTorch pi0 forward/backward passes (CKA cache, True Fisher
    # P2 & P3, Step-0 gradients P3/T1/T2, and 1M-token generic perplexity)
    # ------------------------------------------------------------------
    need_torch_phase = not (
        (out / "p2_hidden_states.npz").exists()
        and (out / "fisher_P2.npz").exists()
        and (out / "fisher_P3.npz").exists()
        and (out / "grad_P3.npz").exists()
        and (out / "base_ppl.json").exists()
    )
    base_ppl: dict[str, float] = _load_json(out / "base_ppl.json") if (out / "base_ppl.json").exists() else {}
    if need_torch_phase:
        model_pi0 = AutoModelForCausalLM.from_pretrained(
            spec.hf_id, torch_dtype=torch.bfloat16, device_map="auto" if n_gpus > 1 else None
        )
        if n_gpus == 1:
            model_pi0 = model_pi0.to(device)
        model_pi0.eval()
        first_device = str(next(model_pi0.parameters()).device)
        try:
            if (fdir / "P2.json").exists():
                p2_items = _load_json(fdir / "P2.json")
                p2_tensors = [torch.tensor(it["token_ids"], dtype=torch.long) for it in p2_items[:32]]
                if not (out / "p2_hidden_states.npz").exists():
                    hs_pi0 = extract_p2_hidden_states_torch(
                        model_pi0, p2_tensors, layer_stride=4, max_tokens=2048, device=first_device
                    )
                    np.savez(out / "p2_hidden_states.npz", **{f"layer_{k}": v for k, v in hs_pi0.items()})

                if not (out / "fisher_P2.npz").exists():
                    p2_fseqs: list[tuple[Any, Any]] = []
                    if p2_fisher_samples_path.exists():
                        p2_conts = _load_json(p2_fisher_samples_path)
                        for it, conts in zip(p2_items, p2_conts):
                            pref = it["token_ids"][:128]
                            for c in conts:
                                c_ids = tok.encode(c, add_special_tokens=False)
                                if c_ids:
                                    full = torch.tensor(pref + c_ids, dtype=torch.long)
                                    mask = torch.tensor([0] * len(pref) + [1] * len(c_ids), dtype=torch.long)
                                    p2_fseqs.append((full, mask))
                                if len(p2_fseqs) >= 1024:
                                    break
                            if len(p2_fseqs) >= 1024:
                                break
                    if not p2_fseqs:
                        p2_fseqs = [(torch.tensor(it["token_ids"], dtype=torch.long), torch.ones(len(it["token_ids"]), dtype=torch.long)) for it in p2_items]
                    f_p2 = estimate_true_diagonal_fisher_torch(model_pi0, p2_fseqs[:1024], device=first_device)
                    np.savez(out / "fisher_P2.npz", **f_p2)

            if (fdir / "P3.json").exists() and (out / "reverse_samples_P3.json").exists():
                p3_items = _load_json(fdir / "P3.json")
                p3_resps = _load_json(out / "reverse_samples_P3.json")
                p3_seqs = _build_token_seqs_from_responses(p3_items, p3_resps, tok, limit=1024)
                if p3_seqs:
                    if not (out / "fisher_P3.npz").exists():
                        f_p3 = estimate_true_diagonal_fisher_torch(model_pi0, p3_seqs[:1024], device=first_device)
                        np.savez(out / "fisher_P3.npz", **f_p3)
                    if not (out / "grad_P3.npz").exists():
                        grad_p3 = _mean_nll_gradient_torch(model_pi0, p3_seqs[:128], device=first_device)
                        np.savez(out / "grad_P3.npz", **grad_p3)

            # Step-0 task training gradients (T1 and T2) for gradient alignment metric
            ds_dir = Path(datasets_dir)
            for task_code in ("T1", "T2"):
                gtask_path = out / f"grad_{task_code}.npz"
                train_pq = ds_dir / f"{task_code}_M1_train.parquet"
                if not gtask_path.exists() and train_pq.exists():
                    tdf = pd.read_parquet(train_pq).head(128)
                    tseqs: list[tuple[Any, Any]] = []
                    for row in tdf.to_dict(orient="records"):
                        fp = format_chat_messages(
                            make_prompt_messages(str(row["prompt"])), add_generation_prompt=True, tokenizer=tok
                        )
                        p_ids = tok.encode(fp, add_special_tokens=False)
                        r_ids = tok.encode(str(row["response"]), add_special_tokens=False)
                        if r_ids:
                            full = torch.tensor((p_ids + r_ids)[:1024], dtype=torch.long)
                            mask = torch.tensor(([0] * len(p_ids) + [1] * len(r_ids))[:1024], dtype=torch.long)
                            tseqs.append((full, mask))
                    if tseqs:
                        grad_t = _mean_nll_gradient_torch(model_pi0, tseqs, device=first_device)
                        np.savez(gtask_path, **grad_t)

            if (fdir / "eval_perplexity_docs.json").exists() and not base_ppl:
                ppl_docs = _load_json(fdir / "eval_perplexity_docs.json")
                base_ppl = compute_generic_perplexity_torch(model_pi0, tok, ppl_docs, device=first_device)
                (out / "base_ppl.json").write_text(json.dumps(base_ppl, indent=2) + "\n", encoding="utf-8")
        finally:
            _free_gpu(model_pi0)
        if on_phase_done is not None:
            on_phase_done("phase_c_torch_fisher_cka_ppl")

    # ------------------------------------------------------------------
    # PHASE D: Base lm-eval scores (clean GPU VRAM; run twice on S1 for pilot gate)
    # ------------------------------------------------------------------
    base_scores_path = out / "base_scores.json"
    if base_scores_path.exists():
        base_scores = _load_json(base_scores_path)
    else:
        eval_dir = Path(evals_root) / f"step0_{size}"
        run_lm_eval_suite(spec.hf_id, eval_dir, tier="A", tensor_parallel_size=tp, seed=42, lean_mode=lean_mode)
        base_scores = collect_lm_eval_scores(eval_dir, tier="A")
        base_scores.update(base_ppl)
        base_scores_path.write_text(json.dumps(base_scores, indent=2) + "\n", encoding="utf-8")
        if on_phase_done is not None:
            on_phase_done("phase_d_base_lm_eval")

    if size == "S1" and not lean_mode and not (out / "base_scores_rerun_b.json").exists():
        rerun_dir = Path(evals_root) / "step0_S1_rerun_b"
        run_lm_eval_suite(spec.hf_id, rerun_dir, tier="A", tensor_parallel_size=tp, seed=43, lean_mode=lean_mode)
        rerun_scores = collect_lm_eval_scores(rerun_dir, tier="A")
        (out / "base_scores_rerun_b.json").write_text(
            json.dumps(rerun_scores, indent=2) + "\n", encoding="utf-8"
        )
        if on_phase_done is not None:
            on_phase_done("phase_d_s1_repro_rerun")

    return {"size": size, "noise_floors": noise_floors, "base_scores": base_scores}


def measure_checkpoint(
    run: RunSpec,
    step: int,
    checkpoint_path: str | Path,
    frozen_dir: str | Path = "artifacts/frozen",
    step0_root: str | Path = "artifacts/step0",
    metrics_parquet: str | Path = "metrics.parquet",
    per_prompt_parquet: str | Path = "artifacts/per_prompt_kl.parquet",
    evals_root: str | Path = "evals",
    device: str = "cuda",
    metrics_shard_dir: str | Path | None = None,
    per_prompt_shard_dir: str | Path | None = None,
    skip_if_exists: bool = False,
) -> list[dict[str, Any]]:
    """Execute every scheduled measurement for `(run, step)` with strict GPU memory phasing.

    When `metrics_shard_dir` is provided (recommended for parallel Modal/SLURM workers),
    writes atomically to `{metrics_shard_dir}/{checkpoint_id}.parquet` with zero write contention.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    plan = build_measurement_plan(run, step)
    if skip_if_exists and metrics_shard_dir is not None:
        existing = Path(metrics_shard_dir) / f"{plan.checkpoint_id}.parquet"
        if existing.exists():
            return pd.read_parquet(existing).to_dict(orient="records")

    fdir = Path(frozen_dir)
    s0_dir = Path(step0_root) / run.size
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    tp = min(n_gpus, 1 if run.model.params_b <= 8.0 else 2)
    noise_floors: dict[str, float] = (
        _load_json(s0_dir / "noise_floors.json") if (s0_dir / "noise_floors.json").exists() else {}
    )
    tok = AutoTokenizer.from_pretrained(run.model.hf_id)

    # For step 0, checkpoint IS base model
    effective_ckpt_path = run.model.hf_id if step == 0 else str(checkpoint_path)
    merged_path, tmp_merged_dir = _materialize_hf_model_path(effective_ckpt_path, run.model.hf_id)

    metric_rows: list[dict[str, Any]] = []
    per_prompt_frames: list[pd.DataFrame] = []
    p1_key = f"P1_{run.task}"

    try:
        # ------------------------------------------------------------------
        # PHASE A: Single vLLM load for all forward-KL (4x) & answer-KL (16x)
        # ------------------------------------------------------------------
        fwd_responses: dict[str, list[list[str]]] = {}
        ans_responses: dict[str, list[list[str]]] = {}

        fwd_n_samples = 2 if run.lean_mode else 4
        ans_n_samples = 8 if run.lean_mode else 16
        probe_item_cap = 128 if run.lean_mode else None
        ppl_max_tokens = 100_000 if run.lean_mode else 1_000_000

        probe_files = [("P1", f"{p1_key}.json"), ("P3", "P3.json"), ("P4", "P4.json")]
        need_vllm = plan.run_token_kl or plan.run_answer_kl
        if need_vllm:
            llm = _create_vllm_engine(merged_path, tensor_parallel_size=tp)
            try:
                if plan.run_token_kl:
                    for probe_code, fname in probe_files:
                        pfile = fdir / fname
                        if not pfile.exists():
                            continue
                        items = _load_json(pfile)[:probe_item_cap]
                        fwd_responses[probe_code] = _sample_responses_batch(
                            merged_path,
                            [str(it["prompt"]) for it in items],
                            n_samples=fwd_n_samples,
                            max_new_tokens=512,
                            temperature=1.0,
                            seed=run.seed * 10_000 + step,
                            tensor_parallel_size=tp,
                            llm=llm,
                            tokenizer=tok,
                        )
                if plan.run_answer_kl:
                    for probe_code, fname in [("P1", f"{p1_key}.json"), ("P3", "P3.json")]:
                        pfile = fdir / fname
                        if not pfile.exists():
                            continue
                        items = _load_json(pfile)[:probe_item_cap]
                        ans_responses[probe_code] = _sample_responses_batch(
                            merged_path,
                            [str(it["prompt"]) for it in items],
                            n_samples=ans_n_samples,
                            max_new_tokens=512,
                            temperature=1.0,
                            seed=run.seed * 10_000 + step + 7,
                            tensor_parallel_size=tp,
                            llm=llm,
                            tokenizer=tok,
                        )
            finally:
                _destroy_vllm(llm)

        # Compute Answer-level KL & TV on CPU from Phase A samples
        if plan.run_answer_kl:
            for probe_code, fname, cache_tag in [
                ("P1", f"{p1_key}.json", p1_key),
                ("P3", "P3.json", "P3"),
            ]:
                pfile = fdir / fname
                base_ans_cache = s0_dir / f"answer_samples_{cache_tag}.json"
                if not (pfile.exists() and base_ans_cache.exists() and probe_code in ans_responses):
                    continue
                items = _load_json(pfile)[:probe_item_cap]
                base_resps = _load_json(base_ans_cache)[:probe_item_cap]
                pi_resps = ans_responses[probe_code]

                fwd_kls: list[float] = []
                tvs: list[float] = []
                by_bench_kl: dict[str, list[float]] = {}
                by_bench_tv: dict[str, list[float]] = {}
                t2_acc_hits: list[float] = []

                for it, r_pi, r_pi0 in zip(items, pi_resps, base_resps):
                    atype = str(it.get("answer_type") or ("move" if run.task == "T1" else "math"))
                    a_pi = [extract_p3_answer(x, atype) for x in r_pi]
                    a_pi0 = [extract_p3_answer(x, atype) for x in r_pi0]
                    res = answer_level_kl_and_tv(a_pi, a_pi0, smoothing_alpha=0.5)
                    fwd_kls.append(res.forward_kl)
                    tvs.append(res.tv)
                    if probe_code == "P3":
                        bname = str(it.get("benchmark", "unknown"))
                        by_bench_kl.setdefault(bname, []).append(res.forward_kl)
                        by_bench_tv.setdefault(bname, []).append(res.tv)
                    if probe_code == "P1" and run.task == "T2" and it.get("ground_truth"):
                        gt = str(it["ground_truth"])
                        t2_acc_hits.append(float(np.mean([grade_math_response(x, gt) for x in r_pi])))

                if fwd_kls:
                    metric_rows.append(make_metric_row(run, step, probe_code, "answer_kl_forward", float(np.mean(fwd_kls))))
                    metric_rows.append(make_metric_row(run, step, probe_code, "answer_tv", float(np.mean(tvs))))
                for bname, vals in by_bench_kl.items():
                    metric_rows.append(make_metric_row(run, step, "P3", f"answer_kl_forward_{bname}", float(np.mean(vals))))
                    metric_rows.append(make_metric_row(run, step, "P3", f"answer_tv_{bname}", float(np.mean(by_bench_tv[bname]))))
                if t2_acc_hits:
                    metric_rows.append(make_metric_row(run, step, "eval", "task_t2_accuracy", float(np.mean(t2_acc_hits))))

        # ------------------------------------------------------------------
        # PHASE B: PyTorch scoring (full-vocab fp32 KL, CKA, generic PPL,
        # and weight/Fisher parameter extraction)
        # ------------------------------------------------------------------
        model_pi0 = AutoModelForCausalLM.from_pretrained(
            run.model.hf_id, torch_dtype=torch.bfloat16, device_map="auto" if n_gpus > 1 else None
        )
        model_pi = AutoModelForCausalLM.from_pretrained(
            merged_path, torch_dtype=torch.bfloat16, device_map="auto" if n_gpus > 1 else None
        )
        if n_gpus == 1:
            model_pi0 = model_pi0.to(device)
            model_pi = model_pi.to(device)
        model_pi0.eval()
        model_pi.eval()
        score_dev = str(next(model_pi.parameters()).device)

        ppl_metrics: dict[str, float] = {}
        try:
            if plan.run_token_kl:
                for probe_code, fname in probe_files:
                    pfile = fdir / fname
                    if not (pfile.exists() and probe_code in fwd_responses):
                        continue
                    items = _load_json(pfile)[:probe_item_cap]
                    df_fwd = _compute_full_vocab_kl_on_samples(
                        model_pi, model_pi0, tok, items, fwd_responses[probe_code],
                        plan.checkpoint_id, probe_code, "forward", device=score_dev,
                    )
                    per_prompt_frames.append(df_fwd)
                    nf = noise_floors.get(probe_code)
                    for col, mbase in [("kl_per_token", "kl_forward_per_token"), ("kl_sum", "kl_forward_sum")]:
                        agg = aggregate_per_prompt_kl(df_fwd, col, noise_floor=nf if col == "kl_per_token" else None)
                        metric_rows.append(
                            make_metric_row(
                                run, step, probe_code, mbase, agg["mean"], agg["ci_low"], agg["ci_high"], agg["below_noise_floor_3x"]
                            )
                        )
                        metric_rows.append(make_metric_row(run, step, probe_code, f"{mbase}_median", agg["median"]))
                        metric_rows.append(make_metric_row(run, step, probe_code, f"{mbase}_p90", agg["p90"]))
                    metric_rows.append(make_metric_row(run, step, probe_code, "entropy_pi", float(df_fwd["entropy_pi"].mean())))
                    metric_rows.append(make_metric_row(run, step, probe_code, "entropy_pi0", float(df_fwd["entropy_pi0"].mean())))

                    rev_cache = s0_dir / f"reverse_samples_{p1_key if probe_code == 'P1' else probe_code}.json"
                    if rev_cache.exists():
                        rev_resps = [r[:fwd_n_samples] for r in _load_json(rev_cache)[:probe_item_cap]]
                        df_rev = _compute_full_vocab_kl_on_samples(
                            model_pi, model_pi0, tok, items, rev_resps,
                            plan.checkpoint_id, probe_code, "reverse", device=score_dev,
                        )
                        per_prompt_frames.append(df_rev)
                        for col, mbase in [("kl_per_token", "kl_reverse_per_token"), ("kl_sum", "kl_reverse_sum")]:
                            agg = aggregate_per_prompt_kl(df_rev, col, noise_floor=nf if col == "kl_per_token" else None)
                            metric_rows.append(
                                make_metric_row(
                                    run, step, probe_code, mbase, agg["mean"], agg["ci_low"], agg["ci_high"], agg["below_noise_floor_3x"]
                                )
                            )

                if (fdir / "P2.json").exists():
                    p2_items = _load_json(fdir / "P2.json")
                    df_p2 = _compute_teacher_forced_p2_kl(model_pi, model_pi0, p2_items, plan.checkpoint_id, device=score_dev)
                    per_prompt_frames.append(df_p2)
                    agg_p2 = aggregate_per_prompt_kl(df_p2, "kl_per_token", noise_floor=noise_floors.get("P2"))
                    metric_rows.append(
                        make_metric_row(
                            run, step, "P2", "kl_teacher_forced_per_token",
                            agg_p2["mean"], agg_p2["ci_low"], agg_p2["ci_high"], agg_p2["below_noise_floor_3x"],
                        )
                    )
                    agg_p2_sum = aggregate_per_prompt_kl(df_p2, "kl_sum")
                    metric_rows.append(
                        make_metric_row(
                            run, step, "P2", "kl_teacher_forced_sum",
                            agg_p2_sum["mean"], agg_p2_sum["ci_low"], agg_p2_sum["ci_high"],
                        )
                    )

            # Linear CKA on 2,048 P2 tokens
            if plan.run_cka and (fdir / "P2.json").exists() and (s0_dir / "p2_hidden_states.npz").exists():
                p2_items = _load_json(fdir / "P2.json")
                p2_tensors = [torch.tensor(it["token_ids"], dtype=torch.long) for it in p2_items[:32]]
                hs_pi = extract_p2_hidden_states_torch(model_pi, p2_tensors, layer_stride=4, max_tokens=2048, device=score_dev)
                with np.load(s0_dir / "p2_hidden_states.npz") as hs_pi0_npz:
                    hs_pi0 = {int(k.replace("layer_", "")): hs_pi0_npz[k] for k in hs_pi0_npz.files}
                mean_cka, _ = cka_every_nth_layer(hs_pi0, hs_pi, stride=4)
                metric_rows.append(make_metric_row(run, step, "P2", "cka_mean", mean_cka))

            # Generic perplexity (1M tokens full, 100k tokens lean)
            if plan.run_full_forgetting and (fdir / "eval_perplexity_docs.json").exists():
                ppl_docs = _load_json(fdir / "eval_perplexity_docs.json")
                ppl_metrics = compute_generic_perplexity_torch(
                    model_pi, tok, ppl_docs, max_tokens=ppl_max_tokens, device=score_dev
                )

            # Compute weight-space deltas & Fisher distance streaming parameter-by-parameter
            # to avoid materializing two full fp32 parameter dicts (65+ GiB on 8B) in CPU RAM.
            if plan.run_weight_deltas or plan.run_fisher_distance:
                pi0_params = dict(model_pi0.named_parameters())
                pi_params = dict(model_pi.named_parameters())
                if plan.run_weight_deltas:
                    per_matrix = []
                    sq_dw_total = 0.0
                    sq_w0_total = 0.0
                    for pname, p0 in pi0_params.items():
                        if pname not in pi_params or p0.ndim != 2:
                            continue
                        w0_arr = p0.detach().float().cpu().numpy()
                        w_arr = pi_params[pname].detach().float().cpu().numpy()
                        m = compute_matrix_delta_metrics(pname, w0_arr, w_arr, top_k=16)
                        per_matrix.append(m)
                        sq_dw_total += m.frobenius**2
                        sq_w0_total += float(np.sum(w0_arr.astype(np.float64) ** 2))
                    global_frob = float(np.sqrt(sq_dw_total))
                    global_rel_frob = global_frob / float(np.sqrt(sq_w0_total)) if sq_w0_total > 0 else 0.0
                    w_agg = {
                        "weight_frobenius_global": global_frob,
                        "weight_rel_frobenius_global": global_rel_frob,
                        "weight_rel_frobenius_mean": float(np.mean([m.rel_frobenius for m in per_matrix])) if per_matrix else 0.0,
                        "weight_spectral_mean": float(np.mean([m.spectral for m in per_matrix])) if per_matrix else 0.0,
                        "weight_stable_rank_mean": float(np.mean([m.stable_rank for m in per_matrix])) if per_matrix else 0.0,
                        "weight_principal_angle_mean_rad": (
                            float(np.mean([m.principal_angle_mean_rad for m in per_matrix])) if per_matrix else 0.0
                        ),
                    }
                    for k, v in w_agg.items():
                        metric_rows.append(make_metric_row(run, step, "weights", k, v))

                if plan.run_fisher_distance:
                    for probe_code in ("P2", "P3"):
                        fpath = s0_dir / f"fisher_{probe_code}.npz"
                        if fpath.exists():
                            fdist = 0.0
                            with np.load(fpath) as f_npz:
                                for pname in f_npz.files:
                                    if pname not in pi0_params or pname not in pi_params:
                                        continue
                                    delta = (
                                        pi_params[pname].detach().float() - pi0_params[pname].detach().float()
                                    ).cpu().numpy().astype(np.float64)
                                    f_arr = np.asarray(f_npz[pname], dtype=np.float64)
                                    fdist += 0.5 * float(np.sum(f_arr * (delta**2)))
                            metric_rows.append(make_metric_row(run, step, probe_code, "fisher_distance", fdist))
        finally:
            _free_gpu(model_pi, model_pi0)

        # Step-0 gradient alignment (stream .npz keys without loading full dicts into RAM)
        if plan.run_grad_alignment and (s0_dir / "grad_P3.npz").exists():
            g_task_path = s0_dir / f"grad_{run.task}.npz"
            if g_task_path.exists():
                with np.load(s0_dir / "grad_P3.npz") as grad_p3, np.load(g_task_path) as grad_task:
                    g_cos, _ = gradient_alignment_cosine(grad_task, grad_p3)
                metric_rows.append(make_metric_row(run, step, "P3", "grad_alignment_global", g_cos))

        # ------------------------------------------------------------------
        # PHASE C: Full forgetting suite (lm-eval on clean GPU VRAM)
        # ------------------------------------------------------------------
        if plan.run_full_forgetting:
            base_scores = _load_json(s0_dir / "base_scores.json") if (s0_dir / "base_scores.json").exists() else {}
            if step == 0 and base_scores:
                ckpt_scores = dict(base_scores)
            else:
                eval_dir = Path(evals_root) / plan.checkpoint_id
                run_lm_eval_suite(
                    merged_path, eval_dir, tier=run.tier, tensor_parallel_size=tp, lean_mode=run.lean_mode
                )
                ckpt_scores = collect_lm_eval_scores(eval_dir, tier=run.tier)
                ckpt_scores.update(ppl_metrics)

            fmetrics = compute_forgetting_metrics(base_scores, ckpt_scores, tier=run.tier)
            if "generic_nll" in ckpt_scores:
                fmetrics["generic_nll"] = ckpt_scores["generic_nll"]
                if "generic_nll" in base_scores:
                    fmetrics["forgetting_abs_generic_nll"] = ckpt_scores["generic_nll"] - base_scores["generic_nll"]
            for k, v in fmetrics.items():
                metric_rows.append(make_metric_row(run, step, "eval", k, v))

        # Frozen linear probe retention at final checkpoint
        if plan.run_linear_probes and (s0_dir / "probe_features.npz").exists():
            with np.load(s0_dir / "probe_features.npz") as pdata:
                for task_tag in ("mmlu_subject", "sst2"):
                    for layer_tag in ("mid", "last"):
                        key_xtr = f"{task_tag}_{layer_tag}_x_train_pi0"
                        key_ytr = f"{task_tag}_y_train"
                        key_xev = f"{task_tag}_{layer_tag}_x_eval_pi0"
                        key_yev = f"{task_tag}_y_eval"
                        key_xev_pi = f"{task_tag}_{layer_tag}_x_eval_pi"
                        if all(k in pdata.files for k in (key_xtr, key_ytr, key_xev, key_yev, key_xev_pi)):
                            pres = train_and_eval_linear_probe(
                                pdata[key_xtr], pdata[key_ytr], pdata[key_xev], pdata[key_xev_pi], pdata[key_yev]
                            )
                            metric_rows.append(
                                make_metric_row(run, step, "probes", f"{task_tag}_{layer_tag}_retention", pres["probe_retention_ratio"])
                            )
                        metric_rows.append(
                            make_metric_row(run, step, "probes", f"{task_tag}_{layer_tag}_drop_abs", pres["probe_drop_abs"])
                        )

        # Persist per-prompt KL and tidy metrics (shard mode for parallel workers, or append mode)
        if per_prompt_frames:
            if per_prompt_shard_dir is not None:
                _write_per_prompt_shard(per_prompt_frames, per_prompt_shard_dir, plan.checkpoint_id)
            else:
                _append_per_prompt_parquet(pd.concat(per_prompt_frames, ignore_index=True), per_prompt_parquet)

        if metric_rows:
            if metrics_shard_dir is not None:
                write_metric_shard(metric_rows, metrics_shard_dir, plan.checkpoint_id)
            else:
                append_metrics_parquet(metric_rows, metrics_parquet)

        return metric_rows
    finally:
        if tmp_merged_dir is not None and tmp_merged_dir.exists():
            shutil.rmtree(tmp_merged_dir, ignore_errors=True)
