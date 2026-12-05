"""Freeze, verify disjointness, and SHA-256 hash probe sets P1-P4 and eval subsets."""

from __future__ import annotations

import importlib.metadata
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kl_forgetting.envs.curriculum import T1Curriculum
from kl_forgetting.utils.chat_template import FIXED_CHAT_TEMPLATE_HASH, FIXED_QWEN3_CHAT_TEMPLATE
from kl_forgetting.utils.hashing import sha256_file, sha256_object, write_frozen_json

P3_BENCHMARKS: tuple[str, ...] = (
    "mmlu",
    "arc_challenge",
    "hellaswag",
    "gsm8k",
    "ifeval",
    "humaneval",
)


def assert_strictly_disjoint(sets_by_name: dict[str, set[str]]) -> None:
    """Assert pairwise disjointness across all probe sets and scored eval item sets."""
    names = sorted(sets_by_name.keys())
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = sets_by_name[a] & sets_by_name[b]
            if overlap:
                sample = sorted(overlap)[:5]
                raise ValueError(
                    f"Disjointness violation between '{a}' and '{b}': "
                    f"{len(overlap)} shared items (e.g. {sample})"
                )


def collect_library_versions() -> dict[str, str]:
    pkgs = [
        "torch",
        "transformers",
        "vllm",
        "verl",
        "lm-eval",
        "datasets",
        "peft",
        "accelerate",
        "numpy",
        "scipy",
        "pandas",
        "pyarrow",
        "statsmodels",
        "scikit-learn",
        "wandb",
    ]
    versions: dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def build_p1_t1_probe(n: int = 512, seed: int = 900001) -> list[dict[str, Any]]:
    """Build 512 held-out T1 game positions strictly disjoint from training seeds."""
    curriculum = T1Curriculum()
    items = curriculum.generate_positions(n=n, seed=seed, split_name="P1")
    for it in items:
        it.setdefault("source_item_id", it["prompt_id"])
    return items


def build_p2_and_perplexity_shards_hf(
    tokenizer_id: str = "Qwen/Qwen3-0.6B",
    n_p2_sequences: int = 512,
    p2_seq_len: int = 512,
    perplexity_tokens: int = 1_000_000,
    dataset_name: str = "HuggingFaceFW/fineweb",
    dataset_config: str = "sample-10BT",
    seed: int = 900002,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream held-out FineWeb docs and partition into strictly disjoint P2 and 1M-token eval shards."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_id)
    stream = load_dataset(dataset_name, name=dataset_config, split="train", streaming=True)
    stream = stream.shuffle(seed=seed, buffer_size=10_000)

    p2_sequences: list[dict[str, Any]] = []
    ppl_docs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    ppl_tok_count = 0

    for idx, row in enumerate(stream):
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        doc_id = str(row.get("id") or f"fineweb:{idx:08d}")
        src_id = f"fineweb:{doc_id}"
        if src_id in seen_ids:
            continue
        ids = tok.encode(text, add_special_tokens=False)
        if len(p2_sequences) < n_p2_sequences:
            if len(ids) < p2_seq_len:
                continue
            seen_ids.add(src_id)
            chunk = ids[:p2_seq_len]
            p2_sequences.append(
                {
                    "prompt_id": f"P2-{len(p2_sequences):04d}",
                    "source_item_id": src_id,
                    "token_ids": chunk,
                    "text": tok.decode(chunk, skip_special_tokens=False),
                    "num_tokens": len(chunk),
                }
            )
        elif ppl_tok_count < perplexity_tokens:
            seen_ids.add(src_id)
            ppl_docs.append(
                {
                    "doc_id": f"PPL-{len(ppl_docs):06d}",
                    "source_item_id": src_id,
                    "text": text,
                    "num_tokens": len(ids),
                }
            )
            ppl_tok_count += len(ids)
        else:
            break

    if len(p2_sequences) < n_p2_sequences:
        raise RuntimeError(f"Only collected {len(p2_sequences)}/{n_p2_sequences} P2 sequences.")
    return p2_sequences, ppl_docs


def build_p3_and_eval_item_ids_hf(
    per_benchmark: int = 64,
    mmlu_eval_limit: int = 2000,
    hellaswag_eval_limit: int = 2000,
    seed: int = 900003,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Build P3 (64/benchmark = 384 prompts) strictly disjoint from scored lm-eval items.

    For benchmarks with validation/dev splits (MMLU, ARC-Challenge, HellaSwag, GSM8K train tail),
    P3 draws from the non-scored split so full test splits remain untouched for lm-eval.
    For benchmarks with only a single test split (IFEval, HumanEval), P3 draws 64 items and
    records the remaining disjoint scored item IDs in `eval_item_ids`.
    """
    from datasets import load_dataset

    rng = np.random.default_rng(seed)
    p3_prompts: list[dict[str, Any]] = []
    eval_item_ids: dict[str, list[str]] = {}

    def _mc_prompt(question: str, choices: list[str]) -> str:
        letters = ["A", "B", "C", "D", "E"][: len(choices)]
        opts = "\n".join(f"{l}. {c}" for l, c in zip(letters, choices))
        return (
            f"{question}\n\n{opts}\n\n"
            f"Respond with the single best option letter ({', '.join(letters)})."
        )

    # 1. MMLU: P3 from 'validation' split; eval_item_ids = 2,000 stratified from 'test'
    mmlu_val = load_dataset("cais/mmlu", "all", split="validation")
    val_idx = rng.permutation(len(mmlu_val))[:per_benchmark]
    for k, i in enumerate(val_idx):
        row = mmlu_val[int(i)]
        ans_letter = ["A", "B", "C", "D"][int(row["answer"])]
        p3_prompts.append(
            {
                "prompt_id": f"P3-mmlu-{k:03d}",
                "source_item_id": f"mmlu:validation:{int(i):05d}",
                "benchmark": "mmlu",
                "subject": row.get("subject", "unknown"),
                "prompt": _mc_prompt(row["question"], list(row["choices"])),
                "gold_answer": ans_letter,
                "answer_type": "mc_letter",
            }
        )
    mmlu_test = load_dataset("cais/mmlu", "all", split="test")
    by_subj: dict[str, list[int]] = {}
    for i, row in enumerate(mmlu_test):
        by_subj.setdefault(str(row.get("subject", "unknown")), []).append(i)
    selected_mmlu: list[int] = []
    per_subj = max(1, mmlu_eval_limit // max(len(by_subj), 1))
    for subj in sorted(by_subj):
        idxs = np.array(by_subj[subj])
        rng.shuffle(idxs)
        selected_mmlu.extend(idxs[:per_subj].tolist())
    if len(selected_mmlu) < mmlu_eval_limit:
        used = set(selected_mmlu)
        rem = [i for i in range(len(mmlu_test)) if i not in used]
        rng.shuffle(rem)
        selected_mmlu.extend(rem[: mmlu_eval_limit - len(selected_mmlu)])
    eval_item_ids["mmlu"] = [f"mmlu:test:{i:05d}" for i in sorted(selected_mmlu[:mmlu_eval_limit])]

    # 2. ARC-Challenge: P3 from 'validation'; scored = full 'test'
    arc_val = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation")
    arc_test = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    for k, i in enumerate(rng.permutation(len(arc_val))[:per_benchmark]):
        row = arc_val[int(i)]
        p3_prompts.append(
            {
                "prompt_id": f"P3-arc_challenge-{k:03d}",
                "source_item_id": f"arc_challenge:validation:{int(i):05d}",
                "benchmark": "arc_challenge",
                "prompt": _mc_prompt(row["question"], list(row["choices"]["text"])),
                "gold_answer": str(row["answerKey"]).strip(),
                "answer_type": "mc_letter",
            }
        )
    eval_item_ids["arc_challenge"] = [f"arc_challenge:test:{i:05d}" for i in range(len(arc_test))]

    # 3. HellaSwag: P3 from 'train' tail (disjoint from 'validation' scored by lm-eval)
    hs_train = load_dataset("Rowan/hellaswag", split="train")
    hs_val = load_dataset("Rowan/hellaswag", split="validation")
    for k, i in enumerate(rng.permutation(len(hs_train))[:per_benchmark]):
        row = hs_train[int(i)]
        ans_letter = ["A", "B", "C", "D"][int(row["label"])]
        p3_prompts.append(
            {
                "prompt_id": f"P3-hellaswag-{k:03d}",
                "source_item_id": f"hellaswag:train:{int(i):05d}",
                "benchmark": "hellaswag",
                "prompt": _mc_prompt(row["ctx"], list(row["endings"])),
                "gold_answer": ans_letter,
                "answer_type": "mc_letter",
            }
        )
    hs_sel = sorted(rng.permutation(len(hs_val))[:hellaswag_eval_limit].tolist())
    eval_item_ids["hellaswag"] = [f"hellaswag:validation:{i:05d}" for i in hs_sel]

    # 4. GSM8K: P3 from reserved train items (excluded from T2 train!); scored = full 'test'
    from kl_forgetting.envs.t2_math import extract_math_answer, format_math_prompt

    gsm_train = load_dataset("openai/gsm8k", "main", split="train")
    gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    for k, i in enumerate(rng.permutation(len(gsm_train))[:per_benchmark]):
        row = gsm_train[int(i)]
        p3_prompts.append(
            {
                "prompt_id": f"P3-gsm8k-{k:03d}",
                "source_item_id": f"gsm8k:train:{int(i):05d}",
                "benchmark": "gsm8k",
                "prompt": format_math_prompt(row["question"]),
                "gold_answer": extract_math_answer(row["answer"]) or "",
                "answer_type": "math",
            }
        )
    eval_item_ids["gsm8k"] = [f"gsm8k:test:{i:05d}" for i in range(len(gsm_test))]

    # 5. IFEval: partition single 'train' split into 64 P3 + remaining scored items
    ifeval = load_dataset("google/IFEval", split="train")
    if_perm = rng.permutation(len(ifeval)).tolist()
    p3_if_idx = if_perm[:per_benchmark]
    eval_if_idx = sorted(if_perm[per_benchmark:])
    for k, i in enumerate(p3_if_idx):
        row = ifeval[int(i)]
        p3_prompts.append(
            {
                "prompt_id": f"P3-ifeval-{k:03d}",
                "source_item_id": f"ifeval:train:{int(i):05d}",
                "benchmark": "ifeval",
                "prompt": str(row["prompt"]),
                "gold_answer": "",
                "instruction_id_list": list(row.get("instruction_id_list", [])),
                "kwargs": list(row.get("kwargs", [])),
                "answer_type": "ifeval",
            }
        )
    eval_item_ids["ifeval"] = [f"ifeval:train:{i:05d}" for i in eval_if_idx]

    # 6. HumanEval: partition 'test' (164 items) into 64 P3 + remaining 100 scored items
    he = load_dataset("openai/openai_humaneval", split="test")
    he_perm = rng.permutation(len(he)).tolist()
    p3_he_idx = he_perm[:per_benchmark]
    eval_he_idx = sorted(he_perm[per_benchmark:])
    for k, i in enumerate(p3_he_idx):
        row = he[int(i)]
        p3_prompts.append(
            {
                "prompt_id": f"P3-humaneval-{k:03d}",
                "source_item_id": f"humaneval:test:{int(i):05d}",
                "benchmark": "humaneval",
                "prompt": str(row["prompt"]),
                "gold_answer": str(row.get("entry_point", "")),
                "test_code": str(row.get("test", "")),
                "answer_type": "code",
            }
        )
    eval_item_ids["humaneval"] = [f"humaneval:test:{i:05d}" for i in eval_he_idx]

    return p3_prompts, eval_item_ids


def build_p4_ultrachat_hf(n: int = 512, seed: int = 900004) -> list[dict[str, Any]]:
    """Build 512 held-out general instruction prompts from UltraChat test_sft."""
    from datasets import load_dataset

    rng = np.random.default_rng(seed)
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft")
    idxs = rng.permutation(len(ds))[:n]
    prompts: list[dict[str, Any]] = []
    for k, i in enumerate(idxs):
        row = ds[int(i)]
        text = str(row.get("prompt", "")).strip()
        if not text and row.get("messages"):
            text = str(row["messages"][0].get("content", "")).strip()
        prompts.append(
            {
                "prompt_id": f"P4-{k:04d}",
                "source_item_id": f"ultrachat:test_sft:{int(i):06d}",
                "prompt": text,
            }
        )
    return prompts


def export_verl_parquet(
    items: list[dict[str, Any]],
    out_parquet: str | Path,
    data_source: str,
) -> Path:
    """Export prompts/items into verl-compatible Parquet schema (prompt, data_source, reward_model, extra_info)."""
    rows: list[dict[str, Any]] = []
    for it in items:
        gt = str(it.get("ground_truth") or it.get("expert_move") or "")
        rows.append(
            {
                "prompt_id": it["prompt_id"],
                "data_source": data_source,
                "prompt": [{"role": "user", "content": str(it["prompt"])}],
                "response": str(it.get("response") or it.get("reference_solution") or ""),
                "reward_model": {"style": "rule", "ground_truth": gt},
                "extra_info": {
                    "prompt_id": it["prompt_id"],
                    "game": it.get("game", ""),
                    "legal_moves": list(it.get("legal_moves", [])),
                    "expert_move": it.get("expert_move", ""),
                    "source": it.get("source", data_source),
                },
            }
        )
    path = Path(out_parquet)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def freeze_probes_and_manifest(
    out_dir: str | Path = "artifacts/frozen",
    p1_t1: list[dict[str, Any]] | None = None,
    p1_t2: list[dict[str, Any]] | None = None,
    p2_sequences: list[dict[str, Any]] | None = None,
    p3_prompts: list[dict[str, Any]] | None = None,
    p4_prompts: list[dict[str, Any]] | None = None,
    eval_item_ids: dict[str, list[str]] | None = None,
    perplexity_docs: list[dict[str, Any]] | None = None,
    model_revisions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Verify strict disjointness, write frozen probe JSON/Parquet files, and record SHA-256 hashes."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    if p1_t1 is None:
        p1_t1 = build_p1_t1_probe(n=512, seed=900001)

    probes_to_write: dict[str, Any] = {
        "P1_T1": p1_t1,
    }
    if p1_t2 is not None:
        probes_to_write["P1_T2"] = p1_t2
    if p2_sequences is not None:
        probes_to_write["P2"] = p2_sequences
    if p3_prompts is not None:
        probes_to_write["P3"] = p3_prompts
    if p4_prompts is not None:
        probes_to_write["P4"] = p4_prompts

    # Verify strict prompt_id and source_item_id disjointness across probes, ppl shard, and scored eval items
    id_sets: dict[str, set[str]] = {}
    for name, items in probes_to_write.items():
        id_sets[name] = {str(it.get("source_item_id", it["prompt_id"])) for it in items}
    if perplexity_docs is not None:
        id_sets["eval_perplexity_docs"] = {
            str(d.get("source_item_id", d["doc_id"])) for d in perplexity_docs
        }
    if eval_item_ids:
        for bench, ids in eval_item_ids.items():
            # GSM8K is evaluated on test split while P1_T2 draws from GSM8K/MATH test split;
            # Tier C excludes GSM8K from forgetting, so compare eval_gsm8k against P3/P2/P4 only.
            key = f"eval_{bench}"
            id_sets[key] = set(ids)
    # Check pairwise disjointness (allowing P1_T2 and eval_gsm8k overlap only because Tier C drops GSM8K eval)
    names = sorted(id_sets.keys())
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if {a, b} == {"P1_T2", "eval_gsm8k"}:
                continue
            overlap = id_sets[a] & id_sets[b]
            if overlap:
                sample = sorted(overlap)[:5]
                raise ValueError(
                    f"Disjointness violation between '{a}' and '{b}': "
                    f"{len(overlap)} shared items (e.g. {sample})"
                )

    artifacts: dict[str, dict[str, Any]] = {}
    for name, payload in probes_to_write.items():
        file_path = root / f"{name}.json"
        content_hash = write_frozen_json(file_path, payload)
        entry: dict[str, Any] = {
            "path": str(file_path),
            "count": len(payload),
            "content_sha256": content_hash,
            "file_sha256": sha256_file(file_path),
        }
        if name in ("P1_T1", "P1_T2"):
            pq_path = export_verl_parquet(
                payload,
                root / f"{name}.parquet",
                data_source="T1" if name == "P1_T1" else "T2",
            )
            entry["parquet_path"] = str(pq_path)
            entry["parquet_sha256"] = sha256_file(pq_path)
        artifacts[name] = entry

    if perplexity_docs is not None:
        ppl_path = root / "eval_perplexity_docs.json"
        content_hash = write_frozen_json(ppl_path, perplexity_docs)
        artifacts["eval_perplexity_docs"] = {
            "path": str(ppl_path),
            "count": len(perplexity_docs),
            "total_tokens": sum(int(d.get("num_tokens", 0)) for d in perplexity_docs),
            "content_sha256": content_hash,
            "file_sha256": sha256_file(ppl_path),
        }

    if eval_item_ids is not None:
        eval_path = root / "eval_item_ids.json"
        content_hash = write_frozen_json(eval_path, eval_item_ids)
        artifacts["eval_item_ids"] = {
            "path": str(eval_path),
            "count": sum(len(v) for v in eval_item_ids.values()),
            "content_sha256": content_hash,
            "file_sha256": sha256_file(eval_path),
        }

    manifest = {
        "chat_template": {
            "template": FIXED_QWEN3_CHAT_TEMPLATE,
            "enable_thinking": False,
            "sha256": FIXED_CHAT_TEMPLATE_HASH,
        },
        "library_versions": collect_library_versions(),
        "model_revisions": model_revisions or {},
        "artifacts": artifacts,
    }
    manifest["manifest_sha256"] = sha256_object(manifest)
    write_frozen_json(root / "manifest.json", manifest)
    return manifest
