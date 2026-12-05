"""T1 curriculum manager, 512 held-out split generator, and self-play/eval arena."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from kl_forgetting.envs.backgammon import BackgammonEnv
from kl_forgetting.envs.base import GameEnv, RewardConfig
from kl_forgetting.envs.connect4 import Connect4Env
from kl_forgetting.envs.nim import NimEnv
from kl_forgetting.envs.tictactoe import TicTacToeEnv

PolicyFn = Callable[[GameEnv], str]

GAME_REGISTRY: dict[str, type[GameEnv]] = {
    "nim": NimEnv,
    "tictactoe": TicTacToeEnv,
    "connect4": Connect4Env,
    "backgammon": BackgammonEnv,
}

DEFAULT_CURRICULUM_WEIGHTS: dict[str, float] = {
    "nim": 0.15,
    "tictactoe": 0.15,
    "connect4": 0.20,
    "backgammon": 0.50,
}


def _gnubg_worker_batch(
    items: list[tuple[Any, dict[str, Any], tuple[int, int]]],
) -> list[str | None]:
    from kl_forgetting.envs.backgammon import GnubgAdapter

    return GnubgAdapter(plies=0).select_moves_batch(items)


def _generate_positions_shard(
    args: tuple[dict[str, float], int, int, str, tuple[int, int], bool, set[tuple[str, str]]],
) -> list[dict[str, Any]]:
    weights, n_shard, shard_seed, split_name, advance_plies, use_batch_gnubg, excluded = args
    curr = T1Curriculum(weights=weights)
    return curr.generate_positions(
        n=n_shard,
        seed=shard_seed,
        split_name=split_name,
        random_advance_plies=advance_plies,
        use_batch_gnubg=use_batch_gnubg,
        deduplicate=False,
        exclude_signatures=excluded,
        _parallel_allowed=False,
    )


def make_game_env(game_name: str, seed: int | None = None) -> GameEnv:
    if game_name not in GAME_REGISTRY:
        raise ValueError(f"Unknown T1 game '{game_name}'. Available: {sorted(GAME_REGISTRY)}")
    env = GAME_REGISTRY[game_name]()
    env.reset(seed=seed)
    return env


@dataclass(frozen=True)
class EpisodeResult:
    game: str
    policy_player: int
    reward: float
    outcome: str  # "win", "loss", "draw", "illegal"
    num_turns: int


def play_episode(
    env: GameEnv,
    policy_fn: PolicyFn,
    opponent_fn: PolicyFn,
    policy_player: int = 0,
    reward_cfg: RewardConfig | None = None,
    max_plies: int = 200,
) -> EpisodeResult:
    """Play a full game between policy_fn and opponent_fn.

    Applies exact T1 rewards: Win = 1.0, Loss = 0.0, Illegal move = -0.5 and immediate forfeit.
    """
    cfg = reward_cfg or RewardConfig()
    game_env = env.clone()
    turns = 0

    while not game_env.is_terminal() and turns < max_plies:
        is_policy_turn = game_env.current_player == policy_player
        if is_policy_turn:
            response = policy_fn(game_env)
            parsed = game_env.parse_move(response)
            if not parsed.is_legal or parsed.canonical_move is None:
                return EpisodeResult(
                    game=game_env.name,
                    policy_player=policy_player,
                    reward=cfg.illegal_move,
                    outcome="illegal",
                    num_turns=turns + 1,
                )
            game_env.apply_move(parsed.canonical_move)
        else:
            opp_response = opponent_fn(game_env)
            parsed = game_env.parse_move(opp_response)
            if parsed.is_legal and parsed.canonical_move is not None:
                game_env.apply_move(parsed.canonical_move)
            else:
                # Fallback for non-policy opponent safety
                game_env.apply_move(game_env.legal_moves()[0])
        turns += 1

    winner = game_env.winner()
    if winner is None:
        return EpisodeResult(game_env.name, policy_player, cfg.draw, "draw", turns)
    if winner == policy_player:
        return EpisodeResult(game_env.name, policy_player, cfg.win, "win", turns)
    return EpisodeResult(game_env.name, policy_player, cfg.loss, "loss", turns)


class T1Curriculum:
    """Manages curriculum sampling, frozen held-out positions, and opponent mixtures."""

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        frozen_base_prob: float = 0.20,
    ) -> None:
        self.weights = dict(weights or DEFAULT_CURRICULUM_WEIGHTS)
        total = sum(self.weights.values())
        self.games = list(self.weights.keys())
        self.probs = np.array([self.weights[g] / total for g in self.games], dtype=np.float64)
        self.frozen_base_prob = frozen_base_prob

    def sample_game_name(self, rng: np.random.Generator) -> str:
        idx = int(rng.choice(len(self.games), p=self.probs))
        return self.games[idx]

    def sample_opponent_type(self, rng: np.random.Generator) -> str:
        """Return 'frozen_base' with p=0.20, else 'self_play'."""
        return "frozen_base" if float(rng.random()) < self.frozen_base_prob else "self_play"

    def generate_positions(
        self,
        n: int,
        seed: int,
        split_name: str = "held_out",
        random_advance_plies: tuple[int, int] = (0, 6),
        use_batch_gnubg: bool = True,
        deduplicate: bool | None = None,
        exclude_signatures: set[tuple[str, str]] | None = None,
        _parallel_allowed: bool = True,
    ) -> list[dict[str, Any]]:
        """Deterministically sample `n` mid-game non-terminal positions for prompts/probes.

        Training and held-out splits must use disjoint seeds (e.g., held_out seed=900001,
        train seed=100001) and `exclude_signatures` to guarantee strict zero overlap.
        Deduplication is enabled by default for held-out/probe splits (n <= 4096) and
        disabled for large multi-epoch training sets (where small games like Tic-Tac-Toe
        have fewer than 5,000 distinct non-terminal states).
        """
        import os
        from concurrent.futures import ProcessPoolExecutor

        from kl_forgetting.envs.backgammon import GnubgAdapter, _to_pov

        if deduplicate is None:
            deduplicate = split_name != "train" and n <= 4096
        excluded = exclude_signatures or set()

        # Fan out large non-deduplicated training sets across all CPU cores
        n_cpus = min(os.cpu_count() or 1, 8)
        if _parallel_allowed and not deduplicate and n >= 4096 and n_cpus > 1:
            base_sz, rem = divmod(n, n_cpus)
            tasks = [
                (
                    self.weights,
                    base_sz + (1 if w < rem else 0),
                    seed + w * 1_000_003,
                    split_name,
                    random_advance_plies,
                    use_batch_gnubg,
                    excluded,
                )
                for w in range(n_cpus)
            ]
            all_recs: list[dict[str, Any]] = []
            with ProcessPoolExecutor(max_workers=n_cpus) as pool:
                for shard_recs in pool.map(_generate_positions_shard, tasks):
                    all_recs.extend(shard_recs)
            for idx, rec in enumerate(all_recs):
                rec["prompt_id"] = f"T1-{split_name}-{idx:05d}"
            return all_recs

        rng = np.random.default_rng(seed)
        records: list[dict[str, Any]] = []
        bg_pending: list[tuple[int, Any, dict[str, Any], tuple[int, int]]] = []
        seen_signatures: set[tuple[str, str]] = set()
        attempt = 0

        # Fast-advance positions without spawning external solvers
        while len(records) < n:
            attempt += 1
            game_name = self.sample_game_name(rng)
            if game_name == "backgammon":
                env: GameEnv = BackgammonEnv(seed=int(rng.integers(0, 2**31 - 1)), use_gnubg=False)
            elif game_name == "connect4" and n >= 2048:
                env = Connect4Env(solver_depth=3)
                env.reset(seed=int(rng.integers(0, 2**31 - 1)))
            else:
                env = make_game_env(game_name, seed=int(rng.integers(0, 2**31 - 1)))

            plies = int(rng.integers(random_advance_plies[0], random_advance_plies[1] + 1))
            for _ in range(plies):
                if env.is_terminal():
                    break
                env.apply_move(env.random_move(rng))
            if env.is_terminal():
                continue

            state_text = env.render_state()
            sig = (game_name, state_text)
            if sig in excluded:
                continue
            if deduplicate and sig in seen_signatures:
                continue
            if deduplicate:
                seen_signatures.add(sig)

            idx = len(records)
            expert_mv = env.expert_move(rng)
            records.append(
                {
                    "prompt_id": f"T1-{split_name}-{idx:04d}",
                    "game": game_name,
                    "prompt": env.render_prompt(include_legal_moves=True),
                    "legal_moves": env.legal_moves(),
                    "expert_move": expert_mv,
                    "state_text": state_text,
                    "current_player": env.current_player,
                    "seed_attempt": attempt,
                }
            )
            if use_batch_gnubg and isinstance(env, BackgammonEnv):
                pov = _to_pov(env.points, env.bar, env.off, env.current_player)
                bg_pending.append((idx, pov, env._legal_turns_map(), env.dice))

        # Upgrade Backgammon labels with batched GNUbg in parallel across CPU cores
        if bg_pending:
            adapter = GnubgAdapter(plies=0)
            if adapter.available:
                n_workers = min(os.cpu_count() or 1, 8) if _parallel_allowed else 1
                batch_inputs = [(pov, turns, dice) for _, pov, turns, dice in bg_pending]
                if n_workers > 1 and len(batch_inputs) >= 500:
                    chunk_sz = max(250, (len(batch_inputs) + n_workers - 1) // n_workers)
                    slices = [
                        batch_inputs[i : i + chunk_sz]
                        for i in range(0, len(batch_inputs), chunk_sz)
                    ]
                    with ProcessPoolExecutor(max_workers=n_workers) as pool:
                        futs = [pool.submit(_gnubg_worker_batch, sl) for sl in slices]
                        gnubg_moves: list[str | None] = []
                        for f in futs:
                            gnubg_moves.extend(f.result())
                else:
                    gnubg_moves = adapter.select_moves_batch(batch_inputs)

                for (rec_idx, _pov, turns, _dice), mv in zip(bg_pending, gnubg_moves):
                    if mv is not None and mv in turns:
                        records[rec_idx]["expert_move"] = mv

        return records

    def evaluate_win_rates(
        self,
        policy_fn: PolicyFn,
        base_policy_fn: PolicyFn | None = None,
        n_games: int = 512,
        seed: int = 777001,
    ) -> dict[str, dict[str, float]]:
        """Evaluate T1 win rates over `n_games` against random, frozen base, and reference engine."""
        rng = np.random.default_rng(seed)
        opponents: dict[str, PolicyFn] = {
            "random": lambda env: f"<move>{env.random_move(rng)}</move>",
            "reference_engine": lambda env: f"<move>{env.expert_move(rng)}</move>",
        }
        if base_policy_fn is not None:
            opponents["frozen_base"] = base_policy_fn

        summary: dict[str, dict[str, float]] = {}
        for opp_name, opp_fn in opponents.items():
            wins = 0
            illegals = 0
            rewards: list[float] = []
            for i in range(n_games):
                game_name = self.sample_game_name(rng)
                env = make_game_env(game_name, seed=int(rng.integers(0, 2**31 - 1)))
                res = play_episode(env, policy_fn=policy_fn, opponent_fn=opp_fn, policy_player=i % 2)
                rewards.append(res.reward)
                if res.outcome == "win":
                    wins += 1
                elif res.outcome == "illegal":
                    illegals += 1
            summary[opp_name] = {
                "win_rate": wins / max(n_games, 1),
                "illegal_rate": illegals / max(n_games, 1),
                "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
            }
        return summary
