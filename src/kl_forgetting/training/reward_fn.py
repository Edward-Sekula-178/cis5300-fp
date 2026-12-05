"""verl custom reward function for T1 (text-game self-play) and T2 (math word problems)."""

from __future__ import annotations

from typing import Any

from kl_forgetting.envs.base import RewardConfig, extract_candidate_move
from kl_forgetting.envs.t2_math import grade_math_response

_DEFAULT_REWARDS = RewardConfig()


def score_t1_move(
    solution_str: str,
    legal_moves: list[str],
    outcome_if_legal: float | None = None,
    expert_move: str | None = None,
    reward_cfg: RewardConfig = _DEFAULT_REWARDS,
) -> float:
    """Score a T1 rollout move.

    - Illegal move: -0.5 (immediate forfeit)
    - If full episode rollout outcome is provided (1.0 win / 0.0 loss / 0.5 draw), return it.
    - Otherwise (single-turn position evaluation), return 1.0 if matching expert move else 0.0.
    """
    legal_norm = {" ".join(m.strip().split()).lower(): m for m in legal_moves}
    cand = extract_candidate_move(solution_str)
    if cand is None:
        return reward_cfg.illegal_move
    norm = " ".join(cand.strip().split()).lower()
    if norm not in legal_norm:
        return reward_cfg.illegal_move
    if outcome_if_legal is not None:
        return float(outcome_if_legal)
    if expert_move is not None:
        return reward_cfg.win if norm == " ".join(expert_move.strip().split()).lower() else reward_cfg.loss
    return reward_cfg.loss


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
) -> float:
    """verl-compatible reward entrypoint (`custom_reward_function.name=compute_score`)."""
    info = extra_info or {}
    if data_source.startswith("T2") or data_source in ("gsm8k", "math", "math_l1_3"):
        return grade_math_response(solution_str, ground_truth)

    if data_source.startswith("T1") or data_source in ("nim", "tictactoe", "connect4", "backgammon"):
        legal_moves = list(info.get("legal_moves", []))
        outcome = info.get("episode_outcome")
        return score_t1_move(
            solution_str=solution_str,
            legal_moves=legal_moves,
            outcome_if_legal=outcome,
            expert_move=ground_truth or info.get("expert_move"),
        )

    raise ValueError(f"Unsupported data_source for reward scoring: {data_source}")
