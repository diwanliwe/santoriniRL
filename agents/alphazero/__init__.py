"""
AlphaZero agent for Santorini.

This module provides a complete AlphaZero implementation with:
- Neural network with policy and value heads
- Monte Carlo Tree Search with PUCT
- Batched GPU inference for parallel game simulation
- Self-play training infrastructure
"""

from .agent import AlphaZeroAgent
from .network import AlphaZeroNetwork, create_network
from .mcts import MCTS, MCTSNode
from .inference import BatchedInferenceServer
from .encoding import (
    ACTION_SIZE,
    encode_action,
    decode_action,
    get_legal_action_mask,
    action_to_move
)
from .self_play import (
    SelfPlayManager,
    run_parallel_self_play,
    play_single_game,
    add_game_results_to_buffer,
    GameResult,
    SelfPlayStats
)

__all__ = [
    # Main agent
    "AlphaZeroAgent",

    # Network
    "AlphaZeroNetwork",
    "create_network",

    # MCTS
    "MCTS",
    "MCTSNode",

    # Inference
    "BatchedInferenceServer",

    # Encoding
    "ACTION_SIZE",
    "encode_action",
    "decode_action",
    "get_legal_action_mask",
    "action_to_move",

    # Self-play
    "SelfPlayManager",
    "run_parallel_self_play",
    "play_single_game",
    "add_game_results_to_buffer",
    "GameResult",
    "SelfPlayStats",
]
