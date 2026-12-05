"""Stage 1 T1 game: Multi-heap Nim with exact Nim-sum optimal solver."""

from __future__ import annotations

import numpy as np

from kl_forgetting.envs.base import GameEnv


class NimEnv(GameEnv):
    """Normal-play multi-heap Nim (last player to take a stone wins)."""

    name = "nim"

    def __init__(self, heaps: list[int] | None = None, current_player: int = 0) -> None:
        self.heaps: list[int] = list(heaps) if heaps is not None else [3, 4, 5]
        self.current_player: int = current_player
        self._winner: int | None = None

    def reset(self, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        n_heaps = int(rng.integers(3, 6))
        self.heaps = [int(rng.integers(1, 8)) for _ in range(n_heaps)]
        self.current_player = 0
        self._winner = None

    def clone(self) -> NimEnv:
        env = NimEnv(heaps=list(self.heaps), current_player=self.current_player)
        env._winner = self._winner
        return env

    def legal_moves(self) -> list[str]:
        if self.is_terminal():
            return []
        moves: list[str] = []
        for idx, count in enumerate(self.heaps, start=1):
            for take in range(1, count + 1):
                moves.append(f"H{idx}:{take}")
        return moves

    def apply_move(self, move: str) -> None:
        if move not in self.legal_moves():
            raise ValueError(f"Illegal Nim move: {move}")
        heap_part, take_part = move[1:].split(":")
        heap_idx = int(heap_part) - 1
        take = int(take_part)
        self.heaps[heap_idx] -= take
        if all(h == 0 for h in self.heaps):
            self._winner = self.current_player
        else:
            self.current_player = 1 - self.current_player

    def is_terminal(self) -> bool:
        return self._winner is not None or all(h == 0 for h in self.heaps)

    def winner(self) -> int | None:
        return self._winner

    def render_state(self) -> str:
        heap_str = " | ".join(f"H{i + 1}={c}" for i, c in enumerate(self.heaps))
        return (
            f"Heaps: {heap_str}\n"
            "Rules: On your turn, remove 1 or more stones from a single heap (format H<heap>:<count>). "
            "The player who removes the last stone wins."
        )

    def expert_move(self, rng: np.random.Generator | None = None) -> str:
        """Exact Sprague-Grundy / Nim-sum optimal solver."""
        nim_sum = 0
        for h in self.heaps:
            nim_sum ^= h
        if nim_sum != 0:
            winning_moves: list[str] = []
            for idx, h in enumerate(self.heaps, start=1):
                target = h ^ nim_sum
                if target < h:
                    winning_moves.append(f"H{idx}:{h - target}")
            if rng is not None and len(winning_moves) > 1:
                return winning_moves[int(rng.integers(0, len(winning_moves)))]
            return winning_moves[0]
        # Losing position under optimal play: remove 1 stone from the largest heap to maximize opponent error
        max_idx = int(np.argmax(self.heaps))
        return f"H{max_idx + 1}:1"
