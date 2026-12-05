"""Tests for T1 text-game curriculum environments, solvers, rewards, and T2 math grading."""

from __future__ import annotations

import numpy as np

from kl_forgetting.data.probes import assert_strictly_disjoint
from kl_forgetting.envs.backgammon import (
    BackgammonEnv,
    _initial_board,
    _to_pov,
    encode_gnubg_position_id,
    generate_legal_turns,
    match_gnubg_move_to_legal,
    parse_gnubg_move_steps,
)
from kl_forgetting.envs.connect4 import Connect4Env
from kl_forgetting.envs.curriculum import T1Curriculum, play_episode
from kl_forgetting.envs.nim import NimEnv
from kl_forgetting.envs.t2_math import extract_math_answer, grade_math_response
from kl_forgetting.envs.tictactoe import TicTacToeEnv
from kl_forgetting.training.reward_fn import compute_score


def test_nim_optimal_solver_wins_nonzero_nimsum() -> None:
    rng = np.random.default_rng(0)
    env = NimEnv(heaps=[3, 4, 5], current_player=0)  # 3 ^ 4 ^ 5 = 2 != 0 -> P0 winning
    res = play_episode(
        env,
        policy_fn=lambda e: f"<move>{e.expert_move(rng)}</move>",
        opponent_fn=lambda e: f"<move>{e.random_move(rng)}</move>",
        policy_player=0,
    )
    assert res.outcome == "win"
    assert res.reward == 1.0


def test_tictactoe_minimax_never_loses() -> None:
    rng = np.random.default_rng(1)
    for game_idx in range(30):
        env = TicTacToeEnv()
        res = play_episode(
            env,
            policy_fn=lambda e: f"<move>{e.expert_move(rng)}</move>",
            opponent_fn=lambda e: f"<move>{e.random_move(rng)}</move>",
            policy_player=game_idx % 2,
        )
        assert res.outcome in ("win", "draw")


def test_connect4_immediate_win_and_illegal_forfeit() -> None:
    env = Connect4Env(solver_depth=3)
    # Place 3 X's on bottom row cols 0,1,2 -> col 4 ("4") wins immediately
    env.board[5][0] = 0
    env.board[5][1] = 0
    env.board[5][2] = 0
    env.current_player = 0
    assert env.expert_move() == "4"

    # Illegal move immediately forfeits with reward -0.5
    res = play_episode(
        env,
        policy_fn=lambda _: "<move>99</move>",
        opponent_fn=lambda e: f"<move>{e.expert_move()}</move>",
        policy_player=0,
    )
    assert res.outcome == "illegal"
    assert res.reward == -0.5


def test_backgammon_rules_bar_and_bearoff() -> None:
    env = BackgammonEnv(seed=42, use_gnubg=False)
    moves = env.legal_moves()
    assert len(moves) > 0
    assert "pass" not in moves
    # Total checkers per side must stay exactly 15 after moves
    for _ in range(10):
        if env.is_terminal():
            break
        mv = env.expert_move()
        env.apply_move(mv)
        p0_total = sum(c for c in env.points if c > 0) + env.bar[0] + env.off[0]
        p1_total = sum(-c for c in env.points if c < 0) + env.bar[1] + env.off[1]
        assert p0_total == 15
        assert p1_total == 15

    # Bearing off scenario: all 15 checkers of P0 in home board, 1 checker on point 2 with roll (6, 5)
    pts = [0] * 24
    pts[1] = 1  # point 2
    pts[23] = -15
    bear_env = BackgammonEnv(points=pts, bar=[0, 0], off=[14, 0], current_player=0, dice=(6, 5), use_gnubg=False)
    assert "2/off" in bear_env.legal_moves()
    bear_env.apply_move("2/off")
    assert bear_env.is_terminal()
    assert bear_env.winner() == 0


def test_gnubg_position_id_and_hint_parsing() -> None:
    # Standard Backgammon starting position must match canonical GNUbg Position ID
    start_pov = _to_pov(_initial_board(), [0, 0], [0, 0], player=0)
    assert encode_gnubg_position_id(start_pov) == "4HPwATDgc/ABMA"

    # Parse chained, hit (*), repeated (2), bar, and off notation
    assert parse_gnubg_move_steps("24/18/13* 13/8(2)") == [
        (24, 18),
        (18, 13),
        (13, 8),
        (13, 8),
    ]
    assert parse_gnubg_move_steps("bar/22 6/off") == [(25, 22), (6, 0)]

    # Match realistic gnubg hint output onto canonical legal_turns key
    legal = generate_legal_turns(start_pov, (3, 1))
    hint_stdout = (
        "    1. Cubeful 2-ply    8/5 6/5                      Eq.: +0.214\n"
        "       0.556 0.172 0.008 - 0.444 0.118 0.005\n"
    )
    matched = match_gnubg_move_to_legal(hint_stdout, legal, start_pov)
    assert matched == "8/5 6/5"


def test_t1_curriculum_disjoint_splits() -> None:
    cur = T1Curriculum()
    p1 = cur.generate_positions(n=32, seed=900001, split_name="P1")
    train = cur.generate_positions(n=32, seed=100001, split_name="train")
    assert len(p1) == 32
    assert_strictly_disjoint(
        {
            "P1": {x["prompt_id"] for x in p1},
            "train": {x["prompt_id"] for x in train},
        }
    )


def test_t2_math_grading_and_verl_reward() -> None:
    assert extract_math_answer("Steps...\n#### 42") == "42"
    assert grade_math_response("Therefore \\boxed{\\frac{1}{2}}", "0.5") == 1.0
    assert grade_math_response("Final answer \\boxed{1,200}", "1200") == 1.0
    assert grade_math_response("Final answer \\boxed{13}", "14") == 0.0
    assert compute_score("T2", "Thus \\boxed{7}", "7") == 1.0
    assert compute_score("T1", "<move>bad</move>", "H1:1", {"legal_moves": ["H1:1", "H1:2"]}) == -0.5
    assert compute_score("T1", "<move>H1:1</move>", "H1:1", {"legal_moves": ["H1:1", "H1:2"]}) == 1.0
