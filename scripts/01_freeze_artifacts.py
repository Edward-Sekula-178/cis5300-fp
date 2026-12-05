#!/usr/bin/env python3
"""Step 1: Freeze & SHA-256 hash probe sets (P1-P4), eval splits, chat template, and training data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from kl_forgetting.config import MODELS
from kl_forgetting.data.expert_gen import format_t2_expert_dataset, generate_t1_expert_dataset
from kl_forgetting.data.probes import (
    build_p1_t1_probe,
    build_p2_and_perplexity_shards_hf,
    build_p3_and_eval_item_ids_hf,
    build_p4_ultrachat_hf,
    export_verl_parquet,
    freeze_probes_and_manifest,
)
from kl_forgetting.envs.t2_math import load_t2_splits


def _resolve_model_revisions() -> dict[str, str]:
    revisions: dict[str, str] = {}
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        for code, spec in MODELS.items():
            try:
                info = api.model_info(spec.hf_id)
                revisions[f"{code}:{spec.hf_id}"] = str(info.sha or "unknown")
            except (OSError, RuntimeError, ValueError):
                revisions[f"{code}:{spec.hf_id}"] = "unresolved"
    except ImportError:
        for code, spec in MODELS.items():
            revisions[f"{code}:{spec.hf_id}"] = "hf-hub-not-installed"
    return revisions


def _count_response_tokens(responses: list[str], tokenizer_id: str | None = None) -> int:
    if tokenizer_id is not None:
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(tokenizer_id)
            return sum(len(tok.encode(r, add_special_tokens=False)) for r in responses)
        except (ImportError, OSError, RuntimeError, ValueError):
            return sum(len(r.split()) for r in responses)
    return sum(len(r.split()) for r in responses)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze & hash P1-P4 probes, eval subsets, model revisions, and training Parquets."
    )
    parser.add_argument("--out-dir", default="artifacts/frozen")
    parser.add_argument("--datasets-dir", default="artifacts/datasets")
    parser.add_argument("--mode", choices=["full", "t1-only"], default="full")
    parser.add_argument("--p1-size", type=int, default=512)
    parser.add_argument("--t1-train-size", type=int, default=64_000)
    parser.add_argument("--seed", type=int, default=900001)
    parser.add_argument("--rls-razor-aligned", action="store_true", default=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    datasets_dir = Path(args.datasets_dir)
    datasets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Freeze P1_T1 (always available locally)
    p1_t1 = build_p1_t1_probe(n=args.p1_size, seed=args.seed)
    held_out_t1_sigs = {(it["game"], it["state_text"]) for it in p1_t1}

    p1_t2: list[dict[str, Any]] | None = None
    p2_seqs: list[dict[str, Any]] | None = None
    ppl_docs: list[dict[str, Any]] | None = None
    p3_prompts: list[dict[str, Any]] | None = None
    p4_prompts: list[dict[str, Any]] | None = None
    eval_item_ids: dict[str, list[str]] | None = None
    model_revisions: dict[str, str] = {}
    t2_train_items: list[dict[str, Any]] = []

    if args.mode == "full":
        model_revisions = _resolve_model_revisions()
        p3_prompts, eval_item_ids = build_p3_and_eval_item_ids_hf(
            per_benchmark=64,
            mmlu_eval_limit=2000,
            hellaswag_eval_limit=2000,
            seed=args.seed + 2,
        )
        # Exclude any GSM8K items placed in P3 from T2 splits to guarantee strict disjointness
        p3_source_ids = {str(it["source_item_id"]) for it in p3_prompts}
        t2_train_items, p1_t2 = load_t2_splits(
            held_out_size=args.p1_size,
            seed=42,
            rls_razor_aligned=args.rls_razor_aligned,
            exclude_source_ids=p3_source_ids,
        )
        p2_seqs, ppl_docs = build_p2_and_perplexity_shards_hf(
            tokenizer_id=MODELS["S1"].hf_id,
            n_p2_sequences=512,
            p2_seq_len=512,
            perplexity_tokens=1_000_000,
            seed=args.seed + 1,
        )
        p4_prompts = build_p4_ultrachat_hf(n=512, seed=args.seed + 3)

    manifest = freeze_probes_and_manifest(
        out_dir=out_dir,
        p1_t1=p1_t1,
        p1_t2=p1_t2,
        p2_sequences=p2_seqs,
        p3_prompts=p3_prompts,
        p4_prompts=p4_prompts,
        eval_item_ids=eval_item_ids,
        perplexity_docs=ppl_docs,
        model_revisions=model_revisions,
    )

    # 2. Build & export M1 expert SFT and M3/M4 GRPO training Parquets + M1 token budgets
    t1_m1_df = generate_t1_expert_dataset(
        num_examples=args.t1_train_size,
        seed=100001,
        held_out_signatures=held_out_t1_sigs,
        out_parquet=datasets_dir / "T1_M1_train.parquet",
    )
    t1_grpo_items = t1_m1_df.to_dict(orient="records")
    export_verl_parquet(t1_grpo_items, datasets_dir / "T1_M3_train.parquet", data_source="T1")
    export_verl_parquet(t1_grpo_items, datasets_dir / "T1_M4_train.parquet", data_source="T1")

    tok_id = MODELS["S1"].hf_id if args.mode == "full" else None
    token_budgets: dict[str, Any] = {
        "T1": {
            "m1_num_examples": len(t1_m1_df),
            "m1_total_response_tokens": _count_response_tokens(
                t1_m1_df["response"].tolist(), tokenizer_id=tok_id
            ),
            "rft_refresh_every_steps": 100,
            "total_steps": 1000,
        }
    }

    if t2_train_items:
        t2_m1_df = format_t2_expert_dataset(
            t2_train_items, out_parquet=datasets_dir / "T2_M1_train.parquet"
        )
        export_verl_parquet(t2_train_items, datasets_dir / "T2_M3_train.parquet", data_source="T2")
        export_verl_parquet(t2_train_items, datasets_dir / "T2_M4_train.parquet", data_source="T2")
        token_budgets["T2"] = {
            "m1_num_examples": len(t2_m1_df),
            "m1_total_response_tokens": _count_response_tokens(
                t2_m1_df["response"].tolist(), tokenizer_id=tok_id
            ),
            "rft_refresh_every_steps": 100,
            "total_steps": 1000,
        }

    (datasets_dir / "token_budgets.json").write_text(
        json.dumps(token_budgets, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Froze manifest to {out_dir / 'manifest.json'}")
    print(f"Chat template SHA-256: {manifest['chat_template']['sha256']}")
    print(f"Manifest SHA-256:      {manifest['manifest_sha256']}")
    for name, meta in manifest["artifacts"].items():
        print(f"  - {name}: count={meta['count']} sha256={meta['content_sha256'][:12]}...")


if __name__ == "__main__":
    main()
