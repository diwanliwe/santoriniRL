"""
Utility functions for Santorini game.
"""

import random
from typing import Optional
from .game import SantoriniGame


def play_random_game(max_moves: int = 100, verbose: bool = True) -> SantoriniGame:
    """
    Play a random game for testing purposes.

    Args:
        max_moves: Maximum number of moves before stopping
        verbose: Whether to print game progress

    Returns:
        The final game state
    """
    game = SantoriniGame()
    moves_made = 0

    if verbose:
        print("Playing random game...")
        print(game.display_board())
        print()

    while not game.is_terminal() and moves_made < max_moves:
        moves = game.get_legal_moves()
        if not moves:
            break

        # Pick random move
        move = random.choice(moves)
        game.make_move(move)
        moves_made += 1

        if verbose:
            print(f"Move {moves_made}: Player {1-game.current_player} moved")
            print(game.display_board())
            print()

            # Pause between moves for readability
            if moves_made % 5 == 0:
                print("---")

    if game.is_terminal():
        if verbose:
            print(f"Game Over! Winner: Player {game.get_winner()}")
    else:
        if verbose:
            print("Game reached move limit")

    return game


def test_game() -> SantoriniGame:
    """
    Test the game engine with some basic moves.

    Returns:
        The game state after testing
    """
    game = SantoriniGame()
    print("Initial Board:")
    print(game.display_board())
    print()

    # Get legal moves
    moves = game.get_legal_moves()
    print(f"Legal moves for Player {game.current_player}: {len(moves)}")
    print(f"First few moves: {moves[:3]}")
    print()

    # Make a move
    if moves:
        move = moves[0]
        print(f"Making move: {move}")
        success = game.make_move(move)
        print(f"Move successful: {success}")
        print()
        print("Board after move:")
        print(game.display_board())
        print()

        # Show state tensor shape
        tensor = game.get_state_tensor()
        print(f"State tensor shape: {tensor.shape}")

    return game
