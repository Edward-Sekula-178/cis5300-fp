"""M2 Rejection-Sampling Fine-Tuning (RFT) pool builder and token-budget matcher."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RFTPoolConfig:
    samples_per_prompt: int = 16
    temperature: float = 1.0
    refresh_every_steps: int = 100
    global_batch_size: int = 64
    max_new_tokens: int = 512


def filter_and_match_token_budget(
    candidates: list[dict[str, Any]],
    target_response_tokens: int,
    token_counter: Callable[[str], int],
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Keep winning/correct samples and trim/cycle to match M1's exact response-token budget.

    Ensures the brief's constraint:
    'M1 and M2 must see the same number of training tokens as each other at a given size.'
    """
    accepted = [c for c in candidates if float(c.get("reward", 0.0)) >= 1.0]
    if not accepted:
        raise RuntimeError("RFT pool has zero accepted (reward >= 1.0) trajectories.")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(accepted))
    selected: list[dict[str, Any]] = []
    running_tokens = 0
    cursor = 0

    while running_tokens < target_response_tokens:
        item = accepted[int(order[cursor % len(order)])]
        n_tok = int(item.get("response_tokens") or token_counter(item["response"]))
        if n_tok <= 0:
            cursor += 1
            continue
        selected.append({**item, "response_tokens": n_tok})
        running_tokens += n_tok
        cursor += 1
        if cursor > max(len(accepted) * 50, 100_000):
            break

    return selected


def save_rft_pool(records: list[dict[str, Any]], out_parquet: str | Path) -> Path:
    out_path = Path(out_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_parquet(out_path, index=False)
    return out_path
