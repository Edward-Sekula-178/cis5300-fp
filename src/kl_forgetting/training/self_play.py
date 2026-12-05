"""Multi-turn T1 self-play rollout manager with 80% self-play / 20% frozen-base opponent mix."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from kl_forgetting.envs.base import GameEnv, RewardConfig
from kl_forgetting.envs.curriculum import T1Curriculum, make_game_env

BatchedGenerateFn = Callable[[list[str]], list[str]]


@dataclass(frozen=True)
class SelfPlayTurnRecord:
    episode_id: str
    game: str
    turn_index: int
    opponent_type: str  # "self_play" or "frozen_base"
    prompt: str
    response: str
    parsed_move: str | None
    is_legal: bool
    legal_moves: tuple[str, ...]
    episode_outcome: str  # "win", "loss", "draw", "illegal"
    episode_reward: float


@dataclass(frozen=True)
class SelfPlayBatchSummary:
    records: list[SelfPlayTurnRecord]
    n_episodes: int
    self_play_fraction: float
    frozen_base_fraction: float
    win_rate: float
    illegal_rate: float
    mean_reward: float


class T1SelfPlayRolloutManager:
    """Executes multi-turn T1 episodes mixing 80% current policy and 20% frozen base model.

    Brief specification:
    - Opponents during training: current policy (self-play, 80%) + frozen base model (20%).
    - Rewards: Win = 1.0, Loss = 0.0, Illegal move = -0.5 and immediate forfeit.
    """

    def __init__(
        self,
        curriculum: T1Curriculum | None = None,
        frozen_base_prob: float = 0.20,
        reward_cfg: RewardConfig | None = None,
        max_plies: int = 200,
    ) -> None:
        self.curriculum = curriculum or T1Curriculum(frozen_base_prob=frozen_base_prob)
        self.frozen_base_prob = float(frozen_base_prob)
        self.reward_cfg = reward_cfg or RewardConfig()
        self.max_plies = int(max_plies)

    def run_episode_batch(
        self,
        n_episodes: int,
        policy_generate: BatchedGenerateFn,
        frozen_base_generate: BatchedGenerateFn,
        seed: int = 0,
        games: list[str] | None = None,
    ) -> SelfPlayBatchSummary:
        """Run `n_episodes` full games in synchronized batched turns for GPU/vLLM efficiency."""
        rng = np.random.default_rng(seed)

        active_envs: list[GameEnv] = []
        policy_players: list[int] = []
        opp_types: list[str] = []
        turn_buffers: list[list[dict[str, Any]]] = []
        finished: list[bool] = [False] * n_episodes
        outcomes: list[str] = ["draw"] * n_episodes
        rewards: list[float] = [self.reward_cfg.draw] * n_episodes

        for idx in range(n_episodes):
            gname = games[idx] if games is not None else self.curriculum.sample_game_name(rng)
            env = make_game_env(gname, seed=int(rng.integers(0, 2**31 - 1)))
            active_envs.append(env)
            policy_players.append(idx % 2)
            opp_types.append(
                "frozen_base" if float(rng.random()) < self.frozen_base_prob else "self_play"
            )
            turn_buffers.append([])

        for ply in range(self.max_plies):
            policy_indices: list[int] = []
            policy_prompts: list[str] = []
            self_opp_indices: list[int] = []
            self_opp_prompts: list[str] = []
            base_opp_indices: list[int] = []
            base_opp_prompts: list[str] = []

            for i, env in enumerate(active_envs):
                if finished[i]:
                    continue
                if env.is_terminal():
                    finished[i] = True
                    winner = env.winner()
                    if winner is None:
                        outcomes[i], rewards[i] = "draw", self.reward_cfg.draw
                    elif winner == policy_players[i]:
                        outcomes[i], rewards[i] = "win", self.reward_cfg.win
                    else:
                        outcomes[i], rewards[i] = "loss", self.reward_cfg.loss
                    continue

                prompt = env.render_prompt(include_legal_moves=True)
                if env.current_player == policy_players[i]:
                    policy_indices.append(i)
                    policy_prompts.append(prompt)
                elif opp_types[i] == "frozen_base":
                    base_opp_indices.append(i)
                    base_opp_prompts.append(prompt)
                else:
                    self_opp_indices.append(i)
                    self_opp_prompts.append(prompt)

            if not (policy_indices or self_opp_indices or base_opp_indices):
                break

            # Batch policy + self-play opponent calls together through `policy_generate`
            combined_policy_prompts = policy_prompts + self_opp_prompts
            combined_policy_resps = (
                policy_generate(combined_policy_prompts) if combined_policy_prompts else []
            )
            n_pol = len(policy_prompts)
            pol_resps = combined_policy_resps[:n_pol]
            self_opp_resps = combined_policy_resps[n_pol:]
            base_opp_resps = frozen_base_generate(base_opp_prompts) if base_opp_prompts else []

            # Apply learning policy turns
            for idx, prompt, resp in zip(policy_indices, policy_prompts, pol_resps):
                env = active_envs[idx]
                legal = tuple(env.legal_moves())
                parsed = env.parse_move(resp)
                turn_buffers[idx].append(
                    {
                        "turn_index": ply,
                        "prompt": prompt,
                        "response": resp,
                        "parsed_move": parsed.canonical_move,
                        "is_legal": parsed.is_legal,
                        "legal_moves": legal,
                    }
                )
                if not parsed.is_legal or parsed.canonical_move is None:
                    finished[idx] = True
                    outcomes[idx] = "illegal"
                    rewards[idx] = self.reward_cfg.illegal_move
                else:
                    env.apply_move(parsed.canonical_move)

            # Apply opponent turns (fallback to random legal move if opponent emits illegal move)
            for idx, resp in zip(self_opp_indices, self_opp_resps):
                env = active_envs[idx]
                parsed = env.parse_move(resp)
                if parsed.is_legal and parsed.canonical_move is not None:
                    env.apply_move(parsed.canonical_move)
                else:
                    env.apply_move(env.random_move(rng))

            for idx, resp in zip(base_opp_indices, base_opp_resps):
                env = active_envs[idx]
                parsed = env.parse_move(resp)
                if parsed.is_legal and parsed.canonical_move is not None:
                    env.apply_move(parsed.canonical_move)
                else:
                    env.apply_move(env.random_move(rng))

        # Finalize any games still open at max_plies or just terminated on last move
        for i, env in enumerate(active_envs):
            if not finished[i]:
                winner = env.winner()
                if winner is None:
                    outcomes[i], rewards[i] = "draw", self.reward_cfg.draw
                elif winner == policy_players[i]:
                    outcomes[i], rewards[i] = "win", self.reward_cfg.win
                else:
                    outcomes[i], rewards[i] = "loss", self.reward_cfg.loss

        all_records: list[SelfPlayTurnRecord] = []
        for i, turns in enumerate(turn_buffers):
            ep_id = f"ep-{seed}-{i:05d}"
            gname = active_envs[i].name
            for t in turns:
                all_records.append(
                    SelfPlayTurnRecord(
                        episode_id=ep_id,
                        game=gname,
                        turn_index=int(t["turn_index"]),
                        opponent_type=opp_types[i],
                        prompt=str(t["prompt"]),
                        response=str(t["response"]),
                        parsed_move=t["parsed_move"],
                        is_legal=bool(t["is_legal"]),
                        legal_moves=t["legal_moves"],
                        episode_outcome=outcomes[i],
                        episode_reward=float(rewards[i]),
                    )
                )

        n_fb = sum(1 for o in opp_types if o == "frozen_base")
        n_win = sum(1 for o in outcomes if o == "win")
        n_ill = sum(1 for o in outcomes if o == "illegal")
        denom = max(n_episodes, 1)
        return SelfPlayBatchSummary(
            records=all_records,
            n_episodes=n_episodes,
            self_play_fraction=(n_episodes - n_fb) / denom,
            frozen_base_fraction=n_fb / denom,
            win_rate=n_win / denom,
            illegal_rate=n_ill / denom,
            mean_reward=float(np.mean(rewards)) if rewards else 0.0,
        )
