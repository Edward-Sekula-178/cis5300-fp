"""T2 Math task: GSM8K train + MATH levels 1-3 answer extraction and exact-match grading."""

from __future__ import annotations

import re
from typing import Any

_GSM8K_HASH_RE = re.compile(r"####\s*([^\n]+)")
_FINAL_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")


def extract_boxed(text: str) -> str | None:
    """Extract content of the last balanced \\boxed{...} expression."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    chars: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            chars.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                chars.append(ch)
        else:
            chars.append(ch)
        i += 1
    return "".join(chars).strip() if depth == 0 else None


def extract_math_answer(text: str) -> str | None:
    """Extract canonical final answer from GSM8K or MATH solution text."""
    if not text:
        return None
    boxed = extract_boxed(text)
    if boxed is not None:
        return boxed
    m = _GSM8K_HASH_RE.findall(text)
    if m:
        return m[-1].strip()
    nums = _FINAL_NUM_RE.findall(text)
    if nums:
        return nums[-1].strip()
    return None


def normalize_math_answer(ans: str | None) -> str:
    """Normalize mathematical final answers for strict exact-match grading."""
    if ans is None:
        return ""
    s = ans.strip()
    s = s.replace("$", "").replace(",", "").replace("\\,", "").replace(" ", "")
    s = s.rstrip(".")
    # Canonicalize simple LaTeX \frac{a}{b} -> a/b
    s = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", s)
    # Remove trailing .0 for integer floats
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    return s.lower()


def grade_math_response(response_text: str, ground_truth: str) -> float:
    """Exact-match T2 reward: 1.0 if normalized final answer matches, else 0.0."""
    pred = normalize_math_answer(extract_math_answer(response_text))
    gold = normalize_math_answer(ground_truth)
    if not pred or not gold:
        return 0.0
    if pred == gold:
        return 1.0
    # Numeric equivalence check for exact decimal/fraction equality
    try:
        from fractions import Fraction

        if Fraction(pred) == Fraction(gold):
            return 1.0
    except (ValueError, ZeroDivisionError):
        pass
    return 0.0


def format_math_prompt(problem: str) -> str:
    return (
        "Solve the following math problem step by step. "
        "Put your final answer inside \\boxed{}.\n\n"
        f"Problem:\n{problem}"
    )


MATH_SUBJECTS: tuple[str, ...] = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)


def load_t2_splits(
    held_out_size: int = 512,
    seed: int = 42,
    rls_razor_aligned: bool = True,
    exclude_source_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load GSM8K train + MATH levels 1-3 (all 7 subjects) and 512 held-out test problems.

    When `rls_razor_aligned=True`, mirrors RL's Razor's math split structure (GSM8K train +
    Hendrycks MATH L1-3 across all 7 subjects, balanced test holdout, canonical source_item_ids
    for strict disjointness verification against P3 and lm-eval GSM8K).
    Requires `datasets` (installed in the `train` extra on cluster nodes).
    """
    import numpy as np
    from datasets import load_dataset

    rng = np.random.default_rng(seed)
    excluded = exclude_source_ids or set()

    gsm_train = load_dataset("openai/gsm8k", "main", split="train")
    gsm_test = load_dataset("openai/gsm8k", "main", split="test")

    train_items: list[dict[str, Any]] = []
    gsm_test_pool: list[dict[str, Any]] = []
    math_test_pool: list[dict[str, Any]] = []

    for i, row in enumerate(gsm_train):
        src_id = f"gsm8k:train:{i:05d}"
        if src_id in excluded:
            continue
        ans = extract_math_answer(row["answer"]) or ""
        train_items.append(
            {
                "prompt_id": f"T2-gsm8k-train-{i:05d}",
                "source_item_id": src_id,
                "source": "gsm8k",
                "prompt": format_math_prompt(row["question"]),
                "reference_solution": row["answer"],
                "ground_truth": ans,
            }
        )

    for i, row in enumerate(gsm_test):
        src_id = f"gsm8k:test:{i:05d}"
        if src_id in excluded:
            continue
        ans = extract_math_answer(row["answer"]) or ""
        gsm_test_pool.append(
            {
                "prompt_id": f"T2-gsm8k-test-{i:05d}",
                "source_item_id": src_id,
                "source": "gsm8k",
                "prompt": format_math_prompt(row["question"]),
                "reference_solution": row["answer"],
                "ground_truth": ans,
            }
        )

    # Load MATH levels 1-3 across ALL 7 subjects
    allowed_levels = {"Level 1", "Level 2", "Level 3"}
    for subj in MATH_SUBJECTS:
        math_train = load_dataset("EleutherAI/hendrycks_math", subj, split="train")
        math_test = load_dataset("EleutherAI/hendrycks_math", subj, split="test")
        for i, row in enumerate(math_train):
            if row.get("level") in allowed_levels:
                src_id = f"math:{subj}:train:{i:05d}"
                if src_id in excluded:
                    continue
                ans = extract_math_answer(row["solution"]) or ""
                train_items.append(
                    {
                        "prompt_id": f"T2-math-{subj}-train-{i:05d}",
                        "source_item_id": src_id,
                        "source": "math_l1_3",
                        "subject": subj,
                        "level": row.get("level"),
                        "prompt": format_math_prompt(row["problem"]),
                        "reference_solution": row["solution"],
                        "ground_truth": ans,
                    }
                )
        for i, row in enumerate(math_test):
            if row.get("level") in allowed_levels:
                src_id = f"math:{subj}:test:{i:05d}"
                if src_id in excluded:
                    continue
                ans = extract_math_answer(row["solution"]) or ""
                math_test_pool.append(
                    {
                        "prompt_id": f"T2-math-{subj}-test-{i:05d}",
                        "source_item_id": src_id,
                        "source": "math_l1_3",
                        "subject": subj,
                        "level": row.get("level"),
                        "prompt": format_math_prompt(row["problem"]),
                        "reference_solution": row["solution"],
                        "ground_truth": ans,
                    }
                )

    if rls_razor_aligned:
        # Stratified 50/50 held-out split between GSM8K test and MATH L1-3 test
        n_gsm = min(held_out_size // 2, len(gsm_test_pool))
        n_math = min(held_out_size - n_gsm, len(math_test_pool))
        gsm_idx = rng.permutation(len(gsm_test_pool))[:n_gsm]
        math_idx = rng.permutation(len(math_test_pool))[:n_math]
        held_out = [gsm_test_pool[int(k)] for k in gsm_idx] + [math_test_pool[int(k)] for k in math_idx]
        rng.shuffle(held_out)
    else:
        combined = gsm_test_pool + math_test_pool
        perm = rng.permutation(len(combined))[:held_out_size]
        held_out = [combined[int(k)] for k in perm]

    return train_items, held_out
