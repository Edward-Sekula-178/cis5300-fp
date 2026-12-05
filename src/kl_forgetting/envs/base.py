"""Unified interface for T1 text-game self-play environments."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    win: float = 1.0
    loss: float = 0.0
    draw: float = 0.5
    illegal_move: float = -0.5


@dataclass(frozen=True)
class MoveParseResult:
    raw_extracted: str | None
    canonical_move: str | None
    is_legal: bool


_MOVE_TAG_RE = re.compile(r"<move>\s*(.*?)\s*</move>", re.IGNORECASE | re.DOTALL)
_BOXED_RE = re.compile(r"\\boxed\{\s*(.*?)\s*\}", re.DOTALL)
_FINAL_MOVE_RE = re.compile(r"(?:final\s+move|move)\s*[:=]\s*([^\n]+)", re.IGNORECASE)


def extract_candidate_move(response_text: str) -> str | None:
    """Extract the model's final move string from a text response."""
    if not response_text:
        return None
    matches = _MOVE_TAG_RE.findall(response_text)
    if matches:
        return matches[-1].strip()
    matches = _BOXED_RE.findall(response_text)
    if matches:
        return matches[-1].strip()
    matches = _FINAL_MOVE_RE.findall(response_text)
    if matches:
        return matches[-1].strip().strip("`.* ")
    lines = [ln.strip() for ln in response_text.strip().splitlines() if ln.strip()]
    return lines[-1].strip("`.* ") if lines else None


class GameEnv(ABC):
    """Abstract base class for two-player turn-based text games."""

    name: str
    current_player: int  # 0 or 1

    @abstractmethod
    def reset(self, seed: int | None = None) -> None:
        """Reset to a new initial state deterministically given seed."""

    @abstractmethod
    def clone(self) -> GameEnv:
        """Return a deep copy of the environment state."""

    @abstractmethod
    def legal_moves(self) -> list[str]:
        """Return canonical legal move strings for current_player."""

    @abstractmethod
    def apply_move(self, move: str) -> None:
        """Apply a canonical legal move and advance turn."""

    @abstractmethod
    def is_terminal(self) -> bool:
        """Return True if the game has ended."""

    @abstractmethod
    def winner(self) -> int | None:
        """Return 0 or 1 for winning player, or None for draw / non-terminal."""

    @abstractmethod
    def render_state(self) -> str:
        """Render the board/game state as deterministic, compact text."""

    @abstractmethod
    def expert_move(self, rng: np.random.Generator | None = None) -> str:
        """Return a move selected by the game's reference engine/solver."""

    def normalize_move(self, raw_move: str) -> str:
        return " ".join(raw_move.strip().split())

    def parse_move(self, response_text: str) -> MoveParseResult:
        """Extract and validate a model response against current legal moves."""
        legal = self.legal_moves()
        legal_map = {self.normalize_move(m).lower(): m for m in legal}
        raw = extract_candidate_move(response_text)
        if raw is None:
            return MoveParseResult(None, None, False)
        norm = self.normalize_move(raw).lower()
        if norm in legal_map:
            return MoveParseResult(raw, legal_map[norm], True)
        # Allow selecting by 1-based legal move index if unambiguous and formatted as "#k"
        if norm.startswith("#") and norm[1:].isdigit():
            idx = int(norm[1:]) - 1
            if 0 <= idx < len(legal):
                return MoveParseResult(raw, legal[idx], True)
        return MoveParseResult(raw, None, False)

    def render_prompt(self, include_legal_moves: bool = True) -> str:
        """Render the standardized prompt shown to the policy."""
        moves = self.legal_moves()
        header = (
            f"Game: {self.name}\n"
            f"You are Player {self.current_player + 1}.\n"
            "Choose a single legal move to maximize your chance of winning.\n"
        )
        body = f"\nCurrent State:\n{self.render_state()}\n"
        legal_str = ""
        if include_legal_moves:
            shown = ", ".join(moves)
            legal_str = f"\nLegal Moves ({len(moves)}): {shown}\n"
        footer = "\nRespond with brief reasoning if needed, and end with your chosen move inside <move>...</move> tags."
        return header + body + legal_str + footer

    def random_move(self, rng: np.random.Generator) -> str:
        moves = self.legal_moves()
        return moves[int(rng.integers(0, len(moves)))]

    def serialize(self) -> dict[str, Any]:
        """Serialize state for freezing held-out positions."""
        return {
            "game": self.name,
            "current_player": self.current_player,
            "state_text": self.render_state(),
            "legal_moves": self.legal_moves(),
        }
