"""
Unit tests for Santorini game.
"""

import pytest
import numpy as np
from santorini import SantoriniGame


def test_initialization():
    """Test game initialization."""
    game = SantoriniGame()

    assert game.current_player == 0
    assert not game.game_over
    assert game.winner is None
    assert game.board.shape == (5, 5)
    assert np.all(game.board == 0)

    # Check builder positions
    assert game.builders[0] == [(0, 1), (1, 0)]
    assert game.builders[1] == [(3, 4), (4, 3)]


def test_adjacent_cells():
    """Test getting adjacent cells."""
    game = SantoriniGame()

    # Corner cell
    adjacent = game.get_adjacent_cells(0, 0)
    assert len(adjacent) == 3
    assert (0, 1) in adjacent
    assert (1, 0) in adjacent
    assert (1, 1) in adjacent

    # Middle cell
    adjacent = game.get_adjacent_cells(2, 2)
    assert len(adjacent) == 8


def test_cell_occupation():
    """Test checking if cells are occupied."""
    game = SantoriniGame()

    # Initial builder positions should be occupied
    assert game.is_cell_occupied(0, 1)
    assert game.is_cell_occupied(1, 0)
    assert game.is_cell_occupied(3, 4)
    assert game.is_cell_occupied(4, 3)

    # Empty cells should not be occupied
    assert not game.is_cell_occupied(2, 2)


def test_legal_moves():
    """Test getting legal moves."""
    game = SantoriniGame()

    moves = game.get_legal_moves()
    assert len(moves) > 0

    # All moves should be tuples of (builder_idx, move_to, build_at)
    for move in moves:
        assert len(move) == 3
        builder_idx, move_to, build_at = move
        assert builder_idx in [0, 1]
        assert isinstance(move_to, tuple) and len(move_to) == 2
        assert isinstance(build_at, tuple) and len(build_at) == 2


def test_make_move():
    """Test making a move."""
    game = SantoriniGame()

    initial_player = game.current_player
    moves = game.get_legal_moves()
    move = moves[0]

    success = game.make_move(move)
    assert success

    # Player should have switched
    assert game.current_player != initial_player


def test_game_copy():
    """Test copying game state."""
    game = SantoriniGame()

    # Make a move
    moves = game.get_legal_moves()
    game.make_move(moves[0])

    # Copy the game
    game_copy = game.copy()

    # States should be equal but independent
    assert np.array_equal(game.board, game_copy.board)
    assert game.current_player == game_copy.current_player
    assert game.builders == game_copy.builders

    # Modify copy
    game_copy.make_move(game_copy.get_legal_moves()[0])

    # Original should be unchanged
    assert game.current_player != game_copy.current_player


def test_state_tensor():
    """Test state tensor generation."""
    game = SantoriniGame()

    tensor = game.get_state_tensor()

    # Check shape
    assert tensor.shape == (5, 5, 9)

    # Check that builders are encoded
    assert tensor[0, 1, 5] == 1.0 or tensor[0, 1, 6] == 1.0  # Player 0 builder
    assert tensor[1, 0, 5] == 1.0 or tensor[1, 0, 6] == 1.0  # Player 0 builder


def test_win_condition():
    """Test win condition detection."""
    game = SantoriniGame()

    # Build up to level 2
    game.board[2, 2] = 2
    game.board[2, 3] = 3

    # Move a builder to (2,2)
    game.builders[0][0] = (2, 2)

    # Find a move that goes to level 3
    moves = game.get_legal_moves()
    winning_move = None
    for move in moves:
        if move[1] == (2, 3):  # Moving to level 3
            winning_move = move
            break

    if winning_move:
        game.make_move(winning_move)
        assert game.is_terminal()
        assert game.get_winner() == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
