"""T1 text-game curriculum and T2 math task environments."""

from kl_forgetting.envs.backgammon import BackgammonEnv
from kl_forgetting.envs.base import GameEnv, MoveParseResult, RewardConfig
from kl_forgetting.envs.connect4 import Connect4Env
from kl_forgetting.envs.curriculum import T1Curriculum, make_game_env
from kl_forgetting.envs.nim import NimEnv
from kl_forgetting.envs.tictactoe import TicTacToeEnv

__all__ = [
    "BackgammonEnv",
    "Connect4Env",
    "GameEnv",
    "MoveParseResult",
    "NimEnv",
    "RewardConfig",
    "T1Curriculum",
    "TicTacToeEnv",
    "make_game_env",
]
