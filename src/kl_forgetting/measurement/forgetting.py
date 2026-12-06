"""Forgetting evaluation wrapper for lm-evaluation-harness, recovery metric, and generic perplexity."""

from __future__ import annotations

import inspect
import json
import math
import re
import shlex
import sys
from pathlib import Path
from typing import Any

from kl_forgetting.config import TierCode
from kl_forgetting.envs.base import extract_candidate_move
from kl_forgetting.envs.t2_math import extract_math_answer, normalize_math_answer

CORE_BENCHMARKS_T1: tuple[str, ...] = (
    "mmlu_0shot",
    "mmlu_5shot",
    "arc_challenge",
    "hellaswag",
    "gsm8k",
    "ifeval",
    "humaneval",
)

CORE_BENCHMARKS_T2: tuple[str, ...] = (
    "mmlu_0shot",
    "mmlu_5shot",
    "arc_challenge",
    "hellaswag",
    "ifeval",
    "humaneval",
)


def compute_forgetting_metrics(
    base_scores: dict[str, float],
    ckpt_scores: dict[str, float],
    tier: TierCode,
) -> dict[str, float]:
    """Compute absolute & relative forgetting, mean forgetting, and MMLU 5-shot recovery.

    Brief definitions:
    - Forgetting = base score - checkpoint score (absolute and relative fraction of base)
    - Recovery = 5-shot drop - 0-shot drop (negative means 5-shot prompting recovered drop;
      explicitly reported using the brief's exact sign convention)
    - GSM8K excluded from forgetting average in Tier C (where it is the training task).
    """
    benches = CORE_BENCHMARKS_T2 if tier == "C" else CORE_BENCHMARKS_T1
    out: dict[str, float] = {}
    abs_drops_for_mean: list[float] = []
    rel_drops_for_mean: list[float] = []

    for b in benches:
        if b not in base_scores or b not in ckpt_scores:
            continue
        base_val = float(base_scores[b])
        ckpt_val = float(ckpt_scores[b])
        drop_abs = base_val - ckpt_val
        drop_rel = drop_abs / base_val if base_val > 0.0 else 0.0
        out[f"score_{b}"] = ckpt_val
        out[f"forgetting_abs_{b}"] = drop_abs
        out[f"forgetting_rel_{b}"] = drop_rel
        # Use 0-shot MMLU (not both 0-shot and 5-shot) in mean forgetting to avoid double-counting MMLU
        if b != "mmlu_5shot":
            abs_drops_for_mean.append(drop_abs)
            rel_drops_for_mean.append(drop_rel)

    if abs_drops_for_mean:
        out["forgetting_mean_abs"] = sum(abs_drops_for_mean) / len(abs_drops_for_mean)
        out["forgetting_mean_rel"] = sum(rel_drops_for_mean) / len(rel_drops_for_mean)

    if "forgetting_abs_mmlu_5shot" in out and "forgetting_abs_mmlu_0shot" in out:
        out["mmlu_recovery"] = out["forgetting_abs_mmlu_5shot"] - out["forgetting_abs_mmlu_0shot"]

    return out


def patch_transformers_for_lm_eval() -> None:
    """Patch transformers v5+ compatibility for lm-eval==0.4.7 and Qwen3 no-thinking mode."""
    import transformers
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

    if not hasattr(transformers, "AutoModelForVision2Seq"):
        fallback = getattr(transformers, "AutoModelForImageTextToText", object)
        transformers.AutoModelForVision2Seq = fallback  # type: ignore[attr-defined]

    orig_apply = PreTrainedTokenizerBase.apply_chat_template
    if not getattr(orig_apply, "_kl_forgetting_patched", False):
        sig = inspect.signature(orig_apply)
        accepts_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        has_enable_thinking = "enable_thinking" in sig.parameters or accepts_kwargs

        def _wrapped_apply_chat_template(self: Any, *args: Any, **kwargs: Any) -> Any:
            if has_enable_thinking and "enable_thinking" not in kwargs:
                tpl = getattr(self, "chat_template", None)
                if isinstance(tpl, str) and "enable_thinking" in tpl:
                    kwargs["enable_thinking"] = False
            return orig_apply(self, *args, **kwargs)

        _wrapped_apply_chat_template._kl_forgetting_patched = True  # type: ignore[attr-defined]
        PreTrainedTokenizerBase.apply_chat_template = _wrapped_apply_chat_template  # type: ignore[method-assign]


def _lm_eval_task_specs(
    tier: TierCode,
    lean_mode: bool = False,
) -> list[tuple[str, int, int | None, bool, list[str]]]:
    if lean_mode:
        # 6 verified lm-eval==0.4.7 tasks (humaneval is not shipped in lm-eval==0.4.7).
        # Note: --limit on mmlu applies per-subtask across 57 subjects (8 * 57 = 456 items).
        specs: list[tuple[str, int, int | None, bool, list[str]]] = [
            ("mmlu", 0, 8, False, []),
            ("mmlu", 5, 8, False, []),
            ("arc_challenge", 0, 300, False, []),
            ("hellaswag", 0, 300, False, []),
            ("ifeval", 0, 150, True, []),
        ]
        if tier != "C":
            specs.append(("gsm8k", 0, 150, True, []))
        return specs

    specs = [
        ("mmlu", 0, 2000, False, []),
        ("mmlu", 5, 2000, False, []),
        ("arc_challenge", 0, None, False, []),
        ("hellaswag", 0, 2000, False, []),
        ("ifeval", 0, None, True, []),
        ("humaneval", 0, None, True, []),
    ]
    if tier != "C":
        specs.append(("gsm8k", 0, None, True, []))
    return specs


def build_lm_eval_commands(
    checkpoint_path: str,
    output_dir: str | Path,
    tier: TierCode,
    model_backend: str = "vllm",
    tensor_parallel_size: int = 1,
    batch_size: str = "auto",
    seed: int = 42,
    python_exe: str = "python3",
    lean_mode: bool = False,
) -> list[str]:
    """Generate exact lm-evaluation-harness commands with fixed chat template & thinking disabled."""
    out = Path(output_dir)
    if model_backend == "vllm":
        model_args = (
            f"pretrained={checkpoint_path},dtype=bfloat16,"
            f"tensor_parallel_size={tensor_parallel_size},gpu_memory_utilization=0.80,"
            "enforce_eager=True,max_model_len=8192"
        )
    else:
        model_args = f"pretrained={checkpoint_path},dtype=bfloat16"
    common = [
        python_exe or sys.executable,
        "-m",
        "kl_forgetting.measurement.lm_eval_cli",
        "--model",
        model_backend,
        "--model_args",
        model_args,
        "--apply_chat_template",
        "--fewshot_as_multiturn",
        "--batch_size",
        batch_size,
        "--seed",
        str(seed),
        "--log_samples",
    ]

    commands: list[str] = []
    for task_name, n_shot, limit, is_gen, extra in _lm_eval_task_specs(tier, lean_mode=lean_mode):
        tag = f"{task_name}_{n_shot}shot" if task_name == "mmlu" else task_name
        cmd = list(common) + [
            "--tasks",
            task_name,
            "--num_fewshot",
            str(n_shot),
            "--output_path",
            str(out / tag),
        ]
        if is_gen:
            cmd.extend(["--gen_kwargs", "temperature=0.0,do_sample=False"])
        if limit is not None:
            cmd.extend(["--limit", str(limit)])
        cmd.extend(extra)
        commands.append(shlex.join(cmd))
    return commands


def run_lm_eval_suite(
    checkpoint_path: str,
    output_dir: str | Path,
    tier: TierCode,
    tensor_parallel_size: int = 1,
    seed: int = 42,
    lean_mode: bool = False,
) -> None:
    """Execute lm-eval suite via vLLM, automatically falling back to HF backend on vLLM errors.

    Resumable per benchmark: skips any task whose results*.json already exists in `output_dir`.
    """
    import subprocess

    out = Path(output_dir)
    task_specs = _lm_eval_task_specs(tier, lean_mode=lean_mode)
    vllm_cmds = build_lm_eval_commands(
        checkpoint_path, out, tier=tier, model_backend="vllm",
        tensor_parallel_size=tensor_parallel_size, seed=seed, python_exe=sys.executable,
        lean_mode=lean_mode,
    )
    hf_cmds = build_lm_eval_commands(
        checkpoint_path, out, tier=tier, model_backend="hf",
        tensor_parallel_size=1, batch_size="auto", seed=seed, python_exe=sys.executable,
        lean_mode=lean_mode,
    )

    use_hf = False
    for (task_name, n_shot, _, _, _), v_cmd, h_cmd in zip(task_specs, vllm_cmds, hf_cmds):
        tag = f"{task_name}_{n_shot}shot" if task_name == "mmlu" else task_name
        tag_dir = out / tag
        if tag_dir.exists() and list(tag_dir.rglob("results*.json")):
            print(f"[lm_eval] Skipping already-completed task {tag}")
            continue
        if not use_hf:
            proc = subprocess.run(v_cmd, shell=True, check=False)
            if proc.returncode == 0:
                continue
            print(f"[WARN] lm_eval vllm backend failed on {tag} (rc={proc.returncode}); falling back to hf backend.")
            use_hf = True
        subprocess.run(h_cmd, shell=True, check=True)


_MC_LETTER_RE = re.compile(r"\b([A-E])\b")


def extract_p3_answer(response_text: str, answer_type: str) -> str:
    """Extract canonical discrete final answer for answer-level KL & TV on P1/P3."""
    text = (response_text or "").strip()
    if answer_type == "move":
        mv = extract_candidate_move(text)
        return " ".join(mv.strip().split()).lower() if mv else "__NONE__"
    if answer_type == "math":
        ans = normalize_math_answer(extract_math_answer(text))
        return ans if ans else "__NONE__"
    if answer_type == "mc_letter":
        # Prefer explicit "Answer: X" or standalone final option letter
        m_explicit = re.findall(r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?([A-E])\)?", text, re.IGNORECASE)
        if m_explicit:
            return m_explicit[-1].upper()
        matches = _MC_LETTER_RE.findall(text.upper())
        return matches[-1] if matches else "__NONE__"
    # Fallback for IFEval / HumanEval: normalize compact canonical answer signature
    if not text:
        return "__NONE__"
    first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    return first_line[:64]


def compute_generic_perplexity_torch(
    model: Any,
    tokenizer: Any,
    docs: list[dict[str, Any]],
    max_tokens: int = 1_000_000,
    seq_len: int = 2048,
    device: str = "cuda",
) -> dict[str, float]:
    """Compute exact per-token NLL and perplexity on a 1M-token web-text shard disjoint from P2."""
    import torch
    import torch.nn.functional as F

    model.eval()
    total_nll = 0.0
    total_toks = 0

    with torch.no_grad():
        for doc in docs:
            if total_toks >= max_tokens:
                break
            ids = tokenizer.encode(str(doc["text"]), add_special_tokens=False)
            if len(ids) < 2:
                continue
            for start in range(0, len(ids) - 1, seq_len):
                if total_toks >= max_tokens:
                    break
                chunk = ids[start : start + seq_len]
                if len(chunk) < 2:
                    continue
                inp = torch.tensor(chunk, dtype=torch.long, device=device).unsqueeze(0)
                logits = model(input_ids=inp).logits[:, :-1, :].float()
                targets = inp[:, 1:]
                loss_sum = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    reduction="sum",
                )
                n_t = int(targets.numel())
                total_nll += float(loss_sum.item())
                total_toks += n_t

    mean_nll = total_nll / max(total_toks, 1)
    return {
        "generic_nll": mean_nll,
        "generic_perplexity": math.exp(min(mean_nll, 80.0)),
        "generic_ppl_tokens": float(total_toks),
    }


def parse_lm_eval_result(result_json_path: str | Path, metric_key: str) -> float:
    data = json.loads(Path(result_json_path).read_text(encoding="utf-8"))
    results = data.get("results", {})
    for task_dict in results.values():
        if metric_key in task_dict:
            return float(task_dict[metric_key])
    raise KeyError(f"Metric '{metric_key}' not found in {result_json_path}")


def collect_lm_eval_scores(eval_dir: str | Path, tier: TierCode) -> dict[str, float]:
    """Parse all completed lm-evaluation-harness result JSONs in `eval_dir` into a flat dict."""
    root = Path(eval_dir)
    metric_map: dict[str, str] = {
        "mmlu_0shot": "acc,none",
        "mmlu_5shot": "acc,none",
        "arc_challenge": "acc_norm,none",
        "hellaswag": "acc_norm,none",
        "ifeval": "prompt_level_strict_acc,none",
        "humaneval": "pass@1,create_test",
    }
    if tier != "C":
        metric_map["gsm8k"] = "exact_match,flexible-extract"

    scores: dict[str, float] = {}
    for tag, mkey in metric_map.items():
        tag_dir = root / tag
        if not tag_dir.exists():
            continue
        json_files = sorted(tag_dir.rglob("results*.json"))
        if not json_files:
            continue
        try:
            scores[tag] = parse_lm_eval_result(json_files[-1], mkey)
        except KeyError:
            if tag == "gsm8k":
                try:
                    scores[tag] = parse_lm_eval_result(json_files[-1], "exact_match,strict-match")
                except KeyError:
                    continue
            continue
    return scores


def run_patched_lm_eval_cli() -> None:
    """Invoke lm-evaluation-harness CLI with transformers v5+ & Qwen3 compatibility shims."""
    patch_transformers_for_lm_eval()
    from lm_eval.__main__ import cli_evaluate

    cli_evaluate()


if __name__ == "__main__":
    run_patched_lm_eval_cli()
