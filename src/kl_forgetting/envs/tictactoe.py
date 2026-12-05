"""Stage 2 T1 game: Tic-Tac-Toe with exact memoized minimax solver."""

from __future__ import annotations

from functools import cache

import numpy as np

from kl_forgetting.envs.base import GameEnv

_WIN_LINES: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)


def _board_winner(board: tuple[int, ...]) -> int | None:
    for a, b, c in _WIN_LINES:
        if board[a] != -1 and board[a] == board[b] == board[c]:
            return board[a]
    return None


@cache
def _minimax(board: tuple[int, ...], player: int) -> tuple[int, int]:
    """Return (best_value_for_player, best_cell_0_to_8)."""
    w = _board_winner(board)
    if w is not None:
        return (1 if w == player else -1, -1)
    if -1 not in board:
        return (0, -1)

    best_val = -2
    best_move = -1
    for i in range(9):
        if board[i] == -1:
            nxt = list(board)
            nxt[i] = player
            val = -_minimax(tuple(nxt), 1 - player)[0]
            if val > best_val:
                best_val = val
                best_move = i
                if best_val == 1:
                    break
    return (best_val, best_move)


class TicTacToeEnv(GameEnv):
    """Standard 3x3 Tic-Tac-Toe with 1..9 cell indexing."""

    name = "tictactoe"

    def __init__(self, board: list[int] | None = None, current_player: int = 0) -> None:
        self.board: list[int] = list(board) if board is not None else [-1] * 9
        self.current_player: int = current_player

    def reset(self, seed: int | None = None) -> None:
        self.board = [-1] * 9
        self.current_player = 0
        if seed is not None:
            # Optionally randomize 0-2 opening moves for position diversity
            rng = np.random.default_rng(seed)
            n_open = int(rng.integers(0, 3))
            for _ in range(n_open):
                if self.is_terminal():
                    break
                self.apply_move(self.random_move(rng))

    def clone(self) -> TicTacToeEnv:
        return TicTacToeEnv(board=list(self.board), current_player=self.current_player)

    def legal_moves(self) -> list[str]:
        if self.is_terminal():
            return []
        return [str(i + 1) for i, cell in enumerate(self.board) if cell == -1]

    def apply_move(self, move: str) -> None:
        if move not in self.legal_moves():
            raise ValueError(f"Illegal TicTacToe move: {move}")
        idx = int(move) - 1
        self.board[idx] = self.current_player
        self.current_player = 1 - self.current_player

    def is_terminal(self) -> bool:
        return self.winner() is not None or (-1 not in self.board)

    def winner(self) -> int | None:
        return _board_winner(tuple(self.board))

    def render_state(self) -> str:
        def sym(i: int) -> str:
            if self.board[i] == 0:
                return "X"
            if self.board[i] == 1:
                return "O"
            return str(i + 1)

        rows = [
            f" {sym(0)} | {sym(1)} | {sym(2)} ",
            "---+---+---",
            f" {sym(3)} | {sym(4)} | {sym(5)} ",
            "---+---+---",
            f" {sym(6)} | {sym(7)} | {sym(8)} ",
        ]
        mark = "X" if self.current_player == 0 else "O"
        return "\n".join(rows) + f"\nPlayer 1 = X, Player 2 = O. You play {mark}. Choose an empty square number (1-9)."

    def expert_move(self, rng: np.random.Generator | None = None) -> str:
        board_t = tuple(self.board)
        best_val = -2
        best_moves: list[int] = []
        for i in range(9):
            if board_t[i] == -1:
                nxt = list(board_t)
                nxt[i] = self.current_player
                val = -_minimax(tuple(nxt), 1 - self.current_player)[0]
                if val > best_val:
                    best_val = val
                    best_moves = [i]
                elif val == best_val:
                    best_moves.append(i)
        if rng is not None and len(best_moves) > 1:
            choice = best_moves[int(rng.integers(0, len(best_moves)))]
        else:
            choice = best_moves[0]
        return str(choice + 1)
