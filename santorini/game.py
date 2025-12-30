"""
Santorini Game Implementation

A two-player abstract strategy game where players move builders and construct buildings
on a 5x5 grid. Win by moving a builder to the third level, or by blocking the opponent
from making any legal moves.
"""

import numpy as np
from copy import deepcopy
from typing import List, Tuple, Optional, Dict


class SantoriniGame:
    """
    Santorini board game implementation.

    Rules:
    - 5x5 grid board with building levels 0-3 and domes (level 4)
    - Each player controls 2 builders
    - Each turn: move one builder to adjacent cell, then build on adjacent cell
    - Win by moving from level 2 to level 3
    - Lose if you cannot make a legal move
    """

    BOARD_SIZE = 5
    MAX_HEIGHT = 3
    DOME = 4

    def __init__(self):
        """Initialize a new Santorini game with default starting positions."""
        # 5x5 board: 0-3 for building levels, 4 for dome
        self.board = np.zeros((self.BOARD_SIZE, self.BOARD_SIZE), dtype=np.int8)

        # Builder positions: [player][builder] = (row, col)
        # Player 0 starts at corners (0,1) and (1,0)
        # Player 1 starts at corners (3,4) and (4,3)
        self.builders: Dict[int, List[Tuple[int, int]]] = {
            0: [(0, 1), (1, 0)],  # Player 0
            1: [(3, 4), (4, 3)]   # Player 1
        }

        self.current_player: int = 0
        self.game_over: bool = False
        self.winner: Optional[int] = None

    def copy(self) -> 'SantoriniGame':
        """Create a deep copy of the game state."""
        new_game = SantoriniGame()
        new_game.board = self.board.copy()
        new_game.builders = deepcopy(self.builders)
        new_game.current_player = self.current_player
        new_game.game_over = self.game_over
        new_game.winner = self.winner
        return new_game

    def get_adjacent_cells(self, row: int, col: int) -> List[Tuple[int, int]]:
        """
        Get all adjacent cells (including diagonals) within board bounds.

        Args:
            row: Row index (0-4)
            col: Column index (0-4)

        Returns:
            List of (row, col) tuples for valid adjacent cells
        """
        adjacent = []
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                new_row, new_col = row + dr, col + dc
                if 0 <= new_row < self.BOARD_SIZE and 0 <= new_col < self.BOARD_SIZE:
                    adjacent.append((new_row, new_col))
        return adjacent

    def is_cell_occupied(self, row: int, col: int) -> bool:
        """Check if a cell has a builder on it."""
        for player_builders in self.builders.values():
            if (row, col) in player_builders:
                return True
        return False

    def can_move_to(self, from_pos: Tuple[int, int], to_pos: Tuple[int, int]) -> bool:
        """
        Check if a builder can move from one position to another.

        Args:
            from_pos: Starting (row, col)
            to_pos: Destination (row, col)

        Returns:
            True if the move is legal, False otherwise
        """
        from_row, from_col = from_pos
        to_row, to_col = to_pos

        # Must be adjacent
        if to_pos not in self.get_adjacent_cells(from_row, from_col):
            return False

        # Can't move to occupied cell
        if self.is_cell_occupied(to_row, to_col):
            return False

        # Can't move onto dome
        if self.board[to_row, to_col] == self.DOME:
            return False

        # Can't move up more than 1 level
        height_diff = self.board[to_row, to_col] - self.board[from_row, from_col]
        if height_diff > 1:
            return False

        return True

    def can_build_at(self, builder_pos: Tuple[int, int], build_pos: Tuple[int, int]) -> bool:
        """
        Check if a builder can build at a position.

        Args:
            builder_pos: Builder's (row, col)
            build_pos: Target build (row, col)

        Returns:
            True if building is legal, False otherwise
        """
        builder_row, builder_col = builder_pos
        build_row, build_col = build_pos

        # Must be adjacent to builder
        if build_pos not in self.get_adjacent_cells(builder_row, builder_col):
            return False

        # Can't build on occupied cell
        if self.is_cell_occupied(build_row, build_col):
            return False

        # Can't build on dome
        if self.board[build_row, build_col] == self.DOME:
            return False

        return True

    def get_legal_moves(self) -> List[Tuple[int, Tuple[int, int], Tuple[int, int]]]:
        """
        Get all legal moves for current player.

        Returns:
            List of (builder_index, move_to, build_at) tuples
            where builder_index is 0 or 1 (which builder to move)
        """
        legal_moves = []
        current_builders = self.builders[self.current_player]

        for builder_idx, builder_pos in enumerate(current_builders):
            # Try all possible moves for this builder
            for move_to in self.get_adjacent_cells(*builder_pos):
                if self.can_move_to(builder_pos, move_to):
                    # For each valid move, try all possible builds
                    for build_at in self.get_adjacent_cells(*move_to):
                        if self.can_build_at(move_to, build_at):
                            legal_moves.append((builder_idx, move_to, build_at))

        return legal_moves

    def make_move(self, move: Tuple[int, Tuple[int, int], Tuple[int, int]]) -> bool:
        """
        Make a move and return True if successful.

        Args:
            move: Tuple of (builder_index, move_to, build_at)
                 builder_index: 0 or 1 (which builder to move)
                 move_to: (row, col) destination for builder
                 build_at: (row, col) where to build

        Returns:
            True if move was successful, False otherwise
        """
        if self.game_over:
            return False

        builder_idx, move_to, build_at = move

        # Validate move is legal
        if move not in self.get_legal_moves():
            return False

        current_builders = self.builders[self.current_player]
        old_pos = current_builders[builder_idx]

        # Check for win condition BEFORE making the move
        old_height = self.board[old_pos]
        new_height = self.board[move_to]

        # Move the builder
        self.builders[self.current_player][builder_idx] = move_to

        # Check win condition: moved from level 2 to level 3
        if old_height == 2 and new_height == 3:
            self.game_over = True
            self.winner = self.current_player
            return True

        # Build
        build_row, build_col = build_at
        if self.board[build_row, build_col] == self.MAX_HEIGHT:
            # Building on level 3 creates a dome
            self.board[build_row, build_col] = self.DOME
        else:
            # Normal building
            self.board[build_row, build_col] += 1

        # Switch players
        self.current_player = 1 - self.current_player

        # Check if next player can move (if not, current player wins)
        if not self.get_legal_moves():
            self.game_over = True
            self.winner = 1 - self.current_player

        return True

    def is_terminal(self) -> bool:
        """Check if the game is over."""
        return self.game_over

    def get_winner(self) -> Optional[int]:
        """
        Get the winner of the game.

        Returns:
            0 or 1 if game is over, None otherwise
        """
        return self.winner

    def display_board(self) -> str:
        """
        Create a visual representation of the board.

        Returns:
            String representation showing buildings and builders in two grids
        """
        display = []

        # Headers
        display.append("BUILDINGS:      BUILDERS:")
        display.append("   0 1 2 3 4       0 1 2 3 4")
        display.append("  -----------     -----------")

        for row in range(self.BOARD_SIZE):
            # Buildings column
            buildings_str = f"{row}| "
            for col in range(self.BOARD_SIZE):
                height = self.board[row, col]
                if height == self.DOME:
                    cell = "D"
                elif height == 0:
                    cell = "."
                else:
                    cell = str(height)
                buildings_str += cell + " "

            # Builders column
            builders_str = f"  {row}| "
            for col in range(self.BOARD_SIZE):
                builder_symbol = "."
                for player, builders in self.builders.items():
                    if (row, col) in builders:
                        builder_symbol = str(player)
                        break
                builders_str += builder_symbol + " "

            display.append(buildings_str + "   " + builders_str)

        display.append(f"\nCurrent Player: {self.current_player}")
        display.append(f"Game Over: {self.game_over}")
        if self.winner is not None:
            display.append(f"Winner: Player {self.winner}")

        return "\n".join(display)

    def get_state_tensor(self) -> np.ndarray:
        """
        Convert game state to neural network input format.

        Returns:
            numpy array of shape (5, 5, 9) with binary features:
            - Layers 0-3: Building heights (one-hot encoded)
            - Layer 4: Domes
            - Layers 5-6: Current player's builders
            - Layers 7-8: Opponent's builders
        """
        state = np.zeros((self.BOARD_SIZE, self.BOARD_SIZE, 9), dtype=np.float32)

        # Building height layers (0-3)
        for level in range(4):
            state[:, :, level] = (self.board == level).astype(np.float32)

        # Dome layer
        state[:, :, 4] = (self.board == self.DOME).astype(np.float32)

        # Builder layers (current player first, opponent second)
        current = self.current_player
        opponent = 1 - self.current_player

        for i, pos in enumerate(self.builders[current]):
            state[pos[0], pos[1], 5 + i] = 1.0

        for i, pos in enumerate(self.builders[opponent]):
            state[pos[0], pos[1], 7 + i] = 1.0

        return state

    def __repr__(self) -> str:
        """String representation of the game state."""
        return f"SantoriniGame(player={self.current_player}, game_over={self.game_over}, winner={self.winner})"
