"""Stage 4 T1 game: Full Backgammon with gnubg engine adapter and pure-Python fallback."""

from __future__ import annotations

import base64
import itertools
import re
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np

from kl_forgetting.envs.base import GameEnv


def _initial_board() -> list[int]:
    """Standard Backgammon starting position.

    Index i corresponds to point (i + 1) from Player 0's perspective:
    - Positive counts: Player 0 (moves 24 -> 1 -> off)
    - Negative counts: Player 1 (moves 1 -> 24 -> off)
    """
    pts = [0] * 24
    # Player 0 (+): 2 on 24, 5 on 13, 3 on 8, 5 on 6
    pts[23] = 2
    pts[12] = 5
    pts[7] = 3
    pts[5] = 5
    # Player 1 (-): 2 on 1, 5 on 12, 3 on 17, 5 on 19
    pts[0] = -2
    pts[11] = -5
    pts[16] = -3
    pts[18] = -5
    return pts


@dataclass(frozen=True)
class _PovState:
    """Board view normalized so the active player always moves 24 -> 1 -> 0 (off)."""

    points: tuple[int, ...]  # length 24, index 0 = point 1 .. index 23 = point 24; >0 = mine, <0 = opp
    my_bar: int
    opp_bar: int
    my_off: int
    opp_off: int


def _to_pov(points: list[int], bar: list[int], off: list[int], player: int) -> _PovState:
    if player == 0:
        return _PovState(tuple(points), bar[0], bar[1], off[0], off[1])
    flipped = tuple(-points[23 - i] for i in range(24))
    return _PovState(flipped, bar[1], bar[0], off[1], off[0])


def _from_pov(state: _PovState, player: int) -> tuple[list[int], list[int], list[int]]:
    if player == 0:
        return list(state.points), [state.my_bar, state.opp_bar], [state.my_off, state.opp_off]
    pts = [-state.points[23 - i] for i in range(24)]
    return pts, [state.opp_bar, state.my_bar], [state.opp_off, state.my_off]


def _all_in_home(state: _PovState) -> bool:
    if state.my_bar > 0:
        return False
    return all(state.points[i] <= 0 for i in range(6, 24))


def _single_die_moves(state: _PovState, die: int) -> list[tuple[tuple[int, int], _PovState]]:
    """Generate all legal single-checker sub-moves for one die value (1..6).

    Move tuple is (src, dst) where 25=bar, 1..24=points, 0=off.
    """
    results: list[tuple[tuple[int, int], _PovState]] = []
    pts = list(state.points)

    # 1. Must enter from bar if any checkers on bar
    if state.my_bar > 0:
        dst_pt = 25 - die  # 19..24
        dst_idx = dst_pt - 1
        if pts[dst_idx] >= -1:
            new_pts = list(pts)
            new_opp_bar = state.opp_bar
            if new_pts[dst_idx] == -1:
                new_pts[dst_idx] = 1
                new_opp_bar += 1
            else:
                new_pts[dst_idx] += 1
            nxt = _PovState(tuple(new_pts), state.my_bar - 1, new_opp_bar, state.my_off, state.opp_off)
            results.append(((25, dst_pt), nxt))
        return results

    can_bear_off = _all_in_home(state)
    highest_occupied = 0
    if can_bear_off:
        for p in range(6, 0, -1):
            if pts[p - 1] > 0:
                highest_occupied = p
                break

    for src_pt in range(24, 0, -1):
        if pts[src_pt - 1] <= 0:
            continue
        dst_pt = src_pt - die
        if dst_pt >= 1:
            if pts[dst_pt - 1] >= -1:
                new_pts = list(pts)
                new_pts[src_pt - 1] -= 1
                new_opp_bar = state.opp_bar
                if new_pts[dst_pt - 1] == -1:
                    new_pts[dst_pt - 1] = 1
                    new_opp_bar += 1
                else:
                    new_pts[dst_pt - 1] += 1
                nxt = _PovState(tuple(new_pts), 0, new_opp_bar, state.my_off, state.opp_off)
                results.append(((src_pt, dst_pt), nxt))
        elif can_bear_off and (dst_pt == 0 or src_pt == highest_occupied):
            new_pts = list(pts)
            new_pts[src_pt - 1] -= 1
            nxt = _PovState(tuple(new_pts), 0, state.opp_bar, state.my_off + 1, state.opp_off)
            results.append(((src_pt, 0), nxt))

    return results


def _format_step(step: tuple[int, int]) -> str:
    src, dst = step
    s = "bar" if src == 25 else str(src)
    d = "off" if dst == 0 else str(dst)
    return f"{s}/{d}"


def _canonical_turn_str(steps: list[tuple[int, int]]) -> str:
    if not steps:
        return "pass"
    ordered = sorted(steps, key=lambda pair: (-pair[0], -pair[1]))
    return " ".join(_format_step(s) for s in ordered)


def generate_legal_turns(state: _PovState, dice: tuple[int, int]) -> dict[str, _PovState]:
    """Generate all legal full-turn moves obeying official Backgammon rules.

    Enforces:
    - Bar entry priority
    - Using maximum number of dice possible
    - If only 1 of 2 distinct dice can be played, must play the higher die
    - Deduplication by resulting board state (keeping canonical notation)
    """
    d1, d2 = dice
    dice_orders = [[d1, d1, d1, d1]] if d1 == d2 else [[d1, d2], [d2, d1]]

    candidates: list[tuple[int, int, list[tuple[int, int]], _PovState]] = []

    def dfs(curr: _PovState, remaining: list[int], path: list[tuple[int, int]], used_dice: list[int]) -> None:
        if not remaining:
            candidates.append((len(path), max(used_dice, default=0), list(path), curr))
            return
        die = remaining[0]
        next_moves = _single_die_moves(curr, die)
        if not next_moves:
            candidates.append((len(path), max(used_dice, default=0), list(path), curr))
            return
        for step, nxt in next_moves:
            dfs(nxt, remaining[1:], path + [step], used_dice + [die])

    for order in dice_orders:
        dfs(state, order, [], [])

    if not candidates:
        return {"pass": state}

    max_len = max(c[0] for c in candidates)
    if max_len == 0:
        return {"pass": state}

    filtered = [c for c in candidates if c[0] == max_len]
    if max_len == 1 and d1 != d2:
        max_die_used = max(c[1] for c in filtered)
        filtered = [c for c in filtered if c[1] == max_die_used]

    # Deduplicate by resulting state, selecting lexicographically canonical move text
    by_state: dict[_PovState, str] = {}
    for _, _, path, end_state in filtered:
        move_str = _canonical_turn_str(path)
        if end_state not in by_state or move_str < by_state[end_state]:
            by_state[end_state] = move_str

    return {move_str: end_state for end_state, move_str in sorted(by_state.items(), key=lambda kv: kv[1])}


def evaluate_pov_heuristic(state: _PovState) -> float:
    """Fast strategic evaluator for Backgammon (higher is better for the active player).

    Combines pip race advantage, borne-off progress, opponent checkers on bar,
    blots, home-board blocking points, and prime structure.
    """
    if state.my_off == 15:
        return 1000.0
    if state.opp_off == 15:
        return -1000.0

    my_pip = state.my_bar * 25
    opp_pip = state.opp_bar * 25
    my_blots = 0
    opp_blots = 0
    my_made_home = 0
    my_prime_run = 0
    my_best_prime = 0

    for idx in range(24):
        pt = idx + 1
        cnt = state.points[idx]
        if cnt > 0:
            my_pip += cnt * pt
            if cnt == 1:
                my_blots += 1
            if cnt >= 2:
                if pt <= 6:
                    my_made_home += 1
                my_prime_run += 1
                my_best_prime = max(my_best_prime, my_prime_run)
            else:
                my_prime_run = 0
        else:
            my_prime_run = 0
            if cnt < 0:
                opp_pip += (-cnt) * (25 - pt)
                if cnt == -1:
                    opp_blots += 1

    score = 0.0
    score += 0.35 * (opp_pip - my_pip)
    score += 4.5 * (state.my_off - state.opp_off)
    score += 6.0 * (state.opp_bar - state.my_bar)
    score -= 2.8 * my_blots
    score += 1.5 * opp_blots
    score += 2.2 * my_made_home
    score += 1.6 * my_best_prime
    return score


def encode_gnubg_position_id(state: _PovState) -> str:
    """Encode a POV Backgammon state into a canonical 14-char GNU Backgammon Position ID.

    Per GNUbg specification:
    - 80-bit little-endian bitstream encoded in base64 (stripping trailing '==').
    - First 25 entries: opponent checkers on opponent's points 1..24, then opponent's bar.
    - Next 25 entries: active (on-roll) player checkers on points 1..24, then active player's bar.
    - Each entry writes k ones followed by a single zero terminator.
    """
    opp_counts = [max(0, -state.points[23 - i]) for i in range(24)] + [state.opp_bar]
    my_counts = [max(0, state.points[i]) for i in range(24)] + [state.my_bar]

    bits: list[int] = []
    for cnt in opp_counts + my_counts:
        bits.extend([1] * cnt)
        bits.append(0)
    if len(bits) > 80:
        raise ValueError(f"Invalid Backgammon checker count: bitstream length {len(bits)} > 80")
    bits.extend([0] * (80 - len(bits)))

    raw = bytearray(10)
    for bit_idx, bit in enumerate(bits):
        if bit:
            raw[bit_idx // 8] |= 1 << (bit_idx % 8)
    return base64.b64encode(bytes(raw)).decode("ascii").rstrip("=")


_GNUBG_TOKEN_RE = re.compile(
    r"(?:bar|\d+)/(?:off|\d+)(?:/(?:off|\d+))*(?:\*)?(?:\(\d+\))?",
    re.IGNORECASE,
)


def parse_gnubg_move_steps(move_text: str) -> list[tuple[int, int]]:
    """Expand GNUbg move notation (e.g. '24/18/13* 13/8(2)' or 'bar/22 6/off') into (src, dst) steps."""
    steps: list[tuple[int, int]] = []
    for raw_tok in _GNUBG_TOKEN_RE.findall(move_text):
        repeat = 1
        m_rep = re.search(r"\((\d+)\)$", raw_tok)
        if m_rep:
            repeat = int(m_rep.group(1))
            raw_tok = raw_tok[: m_rep.start()]
        raw_tok = raw_tok.replace("*", "")
        parts = raw_tok.lower().split("/")
        nodes: list[int] = []
        for p in parts:
            if p == "bar":
                nodes.append(25)
            elif p == "off":
                nodes.append(0)
            else:
                nodes.append(int(p))
        for _ in range(repeat):
            for a, b in itertools.pairwise(nodes):
                steps.append((a, b))
    return steps


def match_gnubg_move_to_legal(
    gnubg_hint_text: str,
    legal_turns: dict[str, _PovState],
    state: _PovState,
) -> str | None:
    """Resolve GNUbg hint output onto our exact canonical legal move key."""
    if not legal_turns:
        return None

    # Look for numbered hint lines first (e.g. "1. Cubeful 2-ply    24/18 13/8   Eq.: +0.123")
    candidate_lines: list[str] = []
    for line in gnubg_hint_text.splitlines():
        stripped = line.strip()
        if re.match(r"^1\.\s+", stripped):
            candidate_lines.append(stripped)
    if not candidate_lines:
        candidate_lines = [gnubg_hint_text]

    for line in candidate_lines:
        # Remove leading ranking/eval metadata up to the move tokens, stop before "Eq.:"
        body = line.split("Eq.:")[0]
        steps = parse_gnubg_move_steps(body)
        if not steps:
            if "cannot move" in body.lower() and "pass" in legal_turns:
                return "pass"
            continue

        canonical = _canonical_turn_str(steps)
        if canonical in legal_turns:
            return canonical

        # Simulate steps on state and match by exact resulting _PovState
        curr = state
        valid = True
        for src, dst in steps:
            die_candidates = [src - dst] if dst > 0 else [d for d in range(src, 7)]
            matched_next: _PovState | None = None
            for die in die_candidates:
                if not (1 <= die <= 6):
                    continue
                for step_pair, nxt in _single_die_moves(curr, die):
                    if step_pair == (src, dst):
                        matched_next = nxt
                        break
                if matched_next is not None:
                    break
            if matched_next is None:
                valid = False
                break
            curr = matched_next
        if valid:
            for mv_key, end_state in legal_turns.items():
                if end_state == curr:
                    return mv_key
    return None


class GnubgAdapter:
    """GNU Backgammon (`gnubg`) CLI adapter for M1 expert generation & fixed-strength eval."""

    def __init__(self, binary: str = "gnubg", plies: int = 0, timeout_s: float = 5.0) -> None:
        self.binary = shutil.which(binary)
        self.plies = int(plies)
        self.timeout_s = float(timeout_s)

    @property
    def available(self) -> bool:
        return self.binary is not None

    def build_gnubg_commands(self, state: _PovState, dice: tuple[int, int]) -> str:
        """Build deterministic tty command script for a single position evaluation."""
        pos_id = encode_gnubg_position_id(state)
        return "\n".join(
            [
                "new game",
                "set output rawboard off",
                f"set evaluation chequerplay evaluation plies {self.plies}",
                f"set board {pos_id}",
                f"set dice {dice[0]} {dice[1]}",
                "hint 1",
                "quit",
                "",
            ]
        )

    def select_move(
        self,
        state: _PovState,
        legal_turns: dict[str, _PovState],
        dice: tuple[int, int],
    ) -> str | None:
        """Query `gnubg -t -q` and map its top hint onto `legal_turns`; None triggers fallback."""
        if len(legal_turns) == 1:
            return next(iter(legal_turns))
        if not self.available or not legal_turns:
            return None

        script = self.build_gnubg_commands(state, dice)
        try:
            proc = subprocess.run(
                [self.binary, "-t", "-q"],
                input=script,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
            if proc.returncode != 0:
                return None
            return match_gnubg_move_to_legal(proc.stdout, legal_turns, state)
        except (OSError, subprocess.TimeoutExpired):
            return None

    def select_moves_batch(
        self,
        items: list[tuple[_PovState, dict[str, _PovState], tuple[int, int]]],
        chunk_size: int = 250,
    ) -> list[str | None]:
        """Batch-query `gnubg -t -q` with one process per chunk (~500x faster than per-move spawn)."""
        if not self.available or not items:
            return [None] * len(items)

        results: list[str | None] = [None] * len(items)
        for start in range(0, len(items), chunk_size):
            chunk = items[start : start + chunk_size]
            lines = [
                "new game",
                "set output rawboard off",
                f"set evaluation chequerplay evaluation plies {self.plies}",
            ]
            for _local_idx, (state, _legal, dice) in enumerate(chunk):
                pos_id = encode_gnubg_position_id(state)
                lines.append(f"set board {pos_id}")
                lines.append(f"set dice {dice[0]} {dice[1]}")
                lines.append("show version")  # deterministic delimiter between hints
                lines.append("hint 1")
            lines.append("quit\n")
            script = "\n".join(lines)

            try:
                proc = subprocess.run(
                    [self.binary, "-t", "-q"],
                    input=script,
                    capture_output=True,
                    text=True,
                    timeout=max(30.0, 0.25 * len(chunk)),
                    check=False,
                )
                if proc.returncode != 0:
                    continue
                # Split output on GNU Backgammon version banner produced by `show version`
                blocks = proc.stdout.split("GNU Backgammon ")
                # blocks[0] is preamble before first `show version`
                hint_blocks = blocks[1:]
                for local_idx, (state, legal_turns, _dice) in enumerate(chunk):
                    if len(legal_turns) == 1:
                        results[start + local_idx] = next(iter(legal_turns))
                    elif local_idx < len(hint_blocks):
                        results[start + local_idx] = match_gnubg_move_to_legal(
                            hint_blocks[local_idx], legal_turns, state
                        )
            except (OSError, subprocess.TimeoutExpired):
                continue
        return results


class BackgammonEnv(GameEnv):
    """Full Backgammon environment with perspective-normalized move notation."""

    name = "backgammon"

    def __init__(
        self,
        points: list[int] | None = None,
        bar: list[int] | None = None,
        off: list[int] | None = None,
        current_player: int = 0,
        dice: tuple[int, int] | None = None,
        seed: int | None = None,
        use_gnubg: bool = True,
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self.points: list[int] = list(points) if points is not None else _initial_board()
        self.bar: list[int] = list(bar) if bar is not None else [0, 0]
        self.off: list[int] = list(off) if off is not None else [0, 0]
        self.current_player: int = current_player
        self.dice: tuple[int, int] = dice if dice is not None else self._roll_dice()
        self._gnubg = GnubgAdapter() if use_gnubg else None
        self._cached_turns: dict[str, _PovState] | None = None

    def _roll_dice(self) -> tuple[int, int]:
        return (int(self._rng.integers(1, 7)), int(self._rng.integers(1, 7)))

    def reset(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)
        self.points = _initial_board()
        self.bar = [0, 0]
        self.off = [0, 0]
        self.current_player = 0
        self.dice = self._roll_dice()
        self._cached_turns = None

    def clone(self) -> BackgammonEnv:
        env = BackgammonEnv(
            points=list(self.points),
            bar=list(self.bar),
            off=list(self.off),
            current_player=self.current_player,
            dice=self.dice,
            use_gnubg=self._gnubg is not None,
        )
        env._rng = np.random.default_rng(int(self._rng.integers(0, 2**31 - 1)))
        return env

    def _legal_turns_map(self) -> dict[str, _PovState]:
        if self._cached_turns is None:
            if self.is_terminal():
                self._cached_turns = {}
            else:
                pov = _to_pov(self.points, self.bar, self.off, self.current_player)
                self._cached_turns = generate_legal_turns(pov, self.dice)
        return self._cached_turns

    def legal_moves(self) -> list[str]:
        return list(self._legal_turns_map().keys())

    def apply_move(self, move: str) -> None:
        turns = self._legal_turns_map()
        if move not in turns:
            raise ValueError(f"Illegal Backgammon move: {move}")
        end_pov = turns[move]
        self.points, self.bar, self.off = _from_pov(end_pov, self.current_player)
        self._cached_turns = None
        if not self.is_terminal():
            self.current_player = 1 - self.current_player
            self.dice = self._roll_dice()

    def is_terminal(self) -> bool:
        return self.off[0] >= 15 or self.off[1] >= 15

    def winner(self) -> int | None:
        if self.off[0] >= 15:
            return 0
        if self.off[1] >= 15:
            return 1
        return None

    def render_state(self) -> str:
        pov = _to_pov(self.points, self.bar, self.off, self.current_player)
        occupied = []
        for pt in range(24, 0, -1):
            c = pov.points[pt - 1]
            if c > 0:
                occupied.append(f"{pt}:Y{c}")
            elif c < 0:
                occupied.append(f"{pt}:O{-c}")
        return (
            f"Dice: {self.dice[0]}-{self.dice[1]}\n"
            f"Bar: You={pov.my_bar}, Opp={pov.opp_bar} | Borne Off: You={pov.my_off}/15, Opp={pov.opp_off}/15\n"
            f"Occupied Points (24->1, Y=yours, O=opponent): {' '.join(occupied)}\n"
            "Rules: Move your checkers from 24 down toward 1 and bear off to 'off'. "
            "Format moves as space-separated sub-moves like '24/18 13/8' or 'pass'."
        )

    def expert_move(self, rng: np.random.Generator | None = None) -> str:
        turns = self._legal_turns_map()
        if not turns:
            raise RuntimeError("No legal moves in terminal Backgammon state")
        if self._gnubg is not None and self._gnubg.available:
            pov = _to_pov(self.points, self.bar, self.off, self.current_player)
            gnubg_choice = self._gnubg.select_move(pov, turns, self.dice)
            if gnubg_choice in turns:
                return gnubg_choice
        best_move = max(turns.items(), key=lambda kv: evaluate_pov_heuristic(kv[1]))[0]
        return best_move
