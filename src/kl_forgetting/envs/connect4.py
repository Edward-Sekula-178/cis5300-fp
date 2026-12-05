"""Stage 3 T1 game: Connect-4 (6x7) with alpha-beta minimax solver."""

from __future__ import annotations

import numpy as np

from kl_forgetting.envs.base import GameEnv

ROWS = 6
COLS = 7
COL_ORDER = (3, 2, 4, 1, 5, 0, 6)


class Connect4Env(GameEnv):
    """Standard 6-row by 7-column Connect-4."""

    name = "connect4"

    def __init__(
        self,
        board: list[list[int]] | None = None,
        current_player: int = 0,
        solver_depth: int = 5,
    ) -> None:
        self.board: list[list[int]] = (
            [list(r) for r in board] if board is not None else [[-1] * COLS for _ in range(ROWS)]
        )
        self.current_player: int = current_player
        self.solver_depth: int = solver_depth
        self._winner: int | None = self._compute_winner()

    def reset(self, seed: int | None = None) -> None:
        self.board = [[-1] * COLS for _ in range(ROWS)]
        self.current_player = 0
        self._winner = None
        if seed is not None:
            rng = np.random.default_rng(seed)
            n_open = int(rng.integers(0, 5))
            for _ in range(n_open):
                if self.is_terminal():
                    break
                self.apply_move(self.random_move(rng))

    def clone(self) -> Connect4Env:
        env = Connect4Env(
            board=self.board,
            current_player=self.current_player,
            solver_depth=self.solver_depth,
        )
        env._winner = self._winner
        return env

    def legal_moves(self) -> list[str]:
        if self.is_terminal():
            return []
        return [str(c + 1) for c in range(COLS) if self.board[0][c] == -1]

    def _drop_row(self, col: int) -> int:
        for r in range(ROWS - 1, -1, -1):
            if self.board[r][col] == -1:
                return r
        raise ValueError(f"Column {col + 1} is full")

    def apply_move(self, move: str) -> None:
        if move not in self.legal_moves():
            raise ValueError(f"Illegal Connect4 move: {move}")
        col = int(move) - 1
        row = self._drop_row(col)
        self.board[row][col] = self.current_player
        if self._check_win_from(row, col, self.current_player):
            self._winner = self.current_player
        self.current_player = 1 - self.current_player

    def _check_win_from(self, row: int, col: int, player: int) -> bool:
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            count = 1
            for sign in (1, -1):
                r, c = row + sign * dr, col + sign * dc
                while 0 <= r < ROWS and 0 <= c < COLS and self.board[r][c] == player:
                    count += 1
                    r += sign * dr
                    c += sign * dc
            if count >= 4:
                return True
        return False

    def _compute_winner(self) -> int | None:
        for r in range(ROWS):
            for c in range(COLS):
                p = self.board[r][c]
                if p != -1 and self._check_win_from(r, c, p):
                    return p
        return None

    def is_terminal(self) -> bool:
        if self._winner is not None:
            return True
        return all(self.board[0][c] != -1 for c in range(COLS))

    def winner(self) -> int | None:
        return self._winner

    def render_state(self) -> str:
        lines = [" 1 2 3 4 5 6 7"]
        for r in range(ROWS):
            row_chars = ["." if c == -1 else ("X" if c == 0 else "O") for c in self.board[r]]
            lines.append(" " + " ".join(row_chars))
        mark = "X" if self.current_player == 0 else "O"
        lines.append(f"Player 1 = X, Player 2 = O. You play {mark}. Choose a column (1-7).")
        return "\n".join(lines)

    def _score_window(self, window: list[int], player: int) -> int:
        opp = 1 - player
        p_cnt = window.count(player)
        o_cnt = window.count(opp)
        empty = window.count(-1)
        if p_cnt == 4:
            return 10000
        if p_cnt == 3 and empty == 1:
            return 12
        if p_cnt == 2 and empty == 2:
            return 3
        if o_cnt == 3 and empty == 1:
            return -14
        if o_cnt == 2 and empty == 2:
            return -3
        return 0

    def _evaluate(self, player: int) -> int:
        score = 0
        # Center column preference
        center = [self.board[r][COLS // 2] for r in range(ROWS)]
        score += 4 * center.count(player)
        # Horizontal
        for r in range(ROWS):
            for c in range(COLS - 3):
                score += self._score_window(self.board[r][c : c + 4], player)
        # Vertical
        for c in range(COLS):
            for r in range(ROWS - 3):
                score += self._score_window([self.board[r + k][c] for k in range(4)], player)
        # Positive diagonal
        for r in range(ROWS - 3):
            for c in range(COLS - 3):
                score += self._score_window([self.board[r + k][c + k] for k in range(4)], player)
        # Negative diagonal
        for r in range(3, ROWS):
            for c in range(COLS - 3):
                score += self._score_window([self.board[r - k][c + k] for k in range(4)], player)
        return score

    def _negamax(self, depth: int, alpha: int, beta: int, player: int) -> tuple[int, int]:
        if self._winner is not None:
            return (100000 + depth if self._winner == player else -(100000 + depth), -1)
        legal_cols = [c for c in COL_ORDER if self.board[0][c] == -1]
        if not legal_cols:
            return (0, -1)
        if depth == 0:
            return (self._evaluate(player), legal_cols[0])

        best_val = -10**9
        best_col = legal_cols[0]
        for col in legal_cols:
            row = self._drop_row(col)
            self.board[row][col] = player
            prev_winner = self._winner
            if self._check_win_from(row, col, player):
                self._winner = player
            val = -self._negamax(depth - 1, -beta, -alpha, 1 - player)[0]
            self.board[row][col] = -1
            self._winner = prev_winner
            if val > best_val:
                best_val = val
                best_col = col
            alpha = max(alpha, val)
            if alpha >= beta:
                break
        return (best_val, best_col)

    def expert_move(self, rng: np.random.Generator | None = None) -> str:
        # Check immediate winning move first
        legal_cols = [c for c in COL_ORDER if self.board[0][c] == -1]
        for col in legal_cols:
            row = self._drop_row(col)
            self.board[row][col] = self.current_player
            won = self._check_win_from(row, col, self.current_player)
            self.board[row][col] = -1
            if won:
                return str(col + 1)
        _, best_col = self._negamax(self.solver_depth, -10**9, 10**9, self.current_player)
        return str(best_col + 1)
