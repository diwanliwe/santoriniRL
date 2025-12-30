"""
Action encoding/decoding for AlphaZero.

The action space is encoded as a flat vector of size 128:
- 2 builders × 8 move directions × 8 build directions = 128 possible actions

Action index = builder_idx * 64 + move_dir * 8 + build_dir

Directions are indexed as:
    0: (-1,-1)  1: (-1,0)  2: (-1,1)
    3: (0,-1)              4: (0,1)
    5: (1,-1)   6: (1,0)   7: (1,1)
"""

import numpy as np
from typing import Tuple, Optional, List
from santorini import SantoriniGame


# 8 possible directions (excluding staying in place)
DIRECTIONS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1)
]

# Pre-compute direction to index mapping
DIR_TO_IDX = {d: i for i, d in enumerate(DIRECTIONS)}

# Total action space size
ACTION_SIZE = 128  # 2 builders * 8 move_dirs * 8 build_dirs


def encode_action(
    builder_idx: int,
    move_to: Tuple[int, int],
    build_at: Tuple[int, int],
    builder_pos: Tuple[int, int]
) -> Optional[int]:
    """
    Encode a game action into an action index.

    Args:
        builder_idx: Which builder (0 or 1)
        move_to: Destination position (row, col)
        build_at: Build position (row, col)
        builder_pos: Current builder position (row, col)

    Returns:
        Action index (0-127) or None if invalid
    """
    # Calculate movement direction
    move_dir = (move_to[0] - builder_pos[0], move_to[1] - builder_pos[1])
    if move_dir not in DIR_TO_IDX:
        return None

    # Calculate build direction (relative to new position)
    build_dir = (build_at[0] - move_to[0], build_at[1] - move_to[1])
    if build_dir not in DIR_TO_IDX:
        return None

    return builder_idx * 64 + DIR_TO_IDX[move_dir] * 8 + DIR_TO_IDX[build_dir]


def decode_action(
    action_idx: int,
    builders: List[Tuple[int, int]]
) -> Optional[Tuple[int, Tuple[int, int], Tuple[int, int]]]:
    """
    Decode an action index into a game action.

    Args:
        action_idx: Action index (0-127)
        builders: List of builder positions [(row, col), (row, col)]

    Returns:
        Tuple of (builder_idx, move_to, build_at) or None if invalid
    """
    if action_idx < 0 or action_idx >= ACTION_SIZE:
        return None

    builder_idx = action_idx // 64
    remainder = action_idx % 64
    move_dir_idx = remainder // 8
    build_dir_idx = remainder % 8

    if builder_idx >= len(builders):
        return None

    builder_pos = builders[builder_idx]
    move_dir = DIRECTIONS[move_dir_idx]
    build_dir = DIRECTIONS[build_dir_idx]

    move_to = (builder_pos[0] + move_dir[0], builder_pos[1] + move_dir[1])
    build_at = (move_to[0] + build_dir[0], move_to[1] + build_dir[1])

    # Validate positions are on board
    if not (0 <= move_to[0] < 5 and 0 <= move_to[1] < 5):
        return None
    if not (0 <= build_at[0] < 5 and 0 <= build_at[1] < 5):
        return None

    return (builder_idx, move_to, build_at)


def get_legal_action_mask(game: SantoriniGame) -> np.ndarray:
    """
    Get a boolean mask of legal actions for the current player.

    Args:
        game: Current game state

    Returns:
        Boolean numpy array of shape (128,) where True = legal action
    """
    mask = np.zeros(ACTION_SIZE, dtype=np.bool_)
    legal_moves = game.get_legal_moves()
    builders = game.builders[game.current_player]

    for builder_idx, move_to, build_at in legal_moves:
        action_idx = encode_action(builder_idx, move_to, build_at, builders[builder_idx])
        if action_idx is not None:
            mask[action_idx] = True

    return mask


def action_to_move(
    action_idx: int,
    game: SantoriniGame
) -> Optional[Tuple[int, Tuple[int, int], Tuple[int, int]]]:
    """
    Convert an action index to a game move, validating it's legal.

    Args:
        action_idx: Action index (0-127)
        game: Current game state

    Returns:
        Valid move tuple or None if the action is illegal
    """
    builders = game.builders[game.current_player]
    move = decode_action(action_idx, builders)

    if move is None:
        return None

    # Validate move is actually legal
    if move not in game.get_legal_moves():
        return None

    return move
