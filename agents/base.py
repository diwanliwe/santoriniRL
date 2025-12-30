"""
Base agent interface for Santorini.
"""

from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Any
from santorini import SantoriniGame


class BaseAgent(ABC):
    """Abstract base class for all Santorini agents."""

    @abstractmethod
    def select_action(
        self,
        game: SantoriniGame,
        temperature: float = 1.0
    ) -> Tuple[int, Tuple[int, int], Tuple[int, int]]:
        """
        Select an action given the current game state.

        Args:
            game: Current game state
            temperature: Exploration temperature (0 = greedy, higher = more random)

        Returns:
            Action tuple: (builder_index, move_to, build_at)
        """
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """Save agent to disk."""
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """Load agent from disk."""
        pass


class RandomAgent(BaseAgent):
    """Random agent for testing and as opponent during training."""

    def __init__(self, seed: Optional[int] = None):
        import random
        self.rng = random.Random(seed)

    def select_action(
        self,
        game: SantoriniGame,
        temperature: float = 1.0
    ) -> Optional[Tuple[int, Tuple[int, int], Tuple[int, int]]]:
        moves = game.get_legal_moves()
        if not moves:
            return None
        return self.rng.choice(moves)

    def save(self, path: str) -> None:
        pass

    def load(self, path: str) -> None:
        pass


class HeuristicAgent(BaseAgent):
    """
    Heuristic agent that prioritizes:
    1. Winning moves (reach level 3)
    2. Blocking opponent's winning moves
    3. Climbing higher
    4. Building near opponents
    """

    def select_action(
        self,
        game: SantoriniGame,
        temperature: float = 1.0
    ) -> Optional[Tuple[int, Tuple[int, int], Tuple[int, int]]]:
        legal = game.get_legal_moves()
        if not legal:
            return None

        cur = game.builders[game.current_player]
        opp = game.builders[1 - game.current_player]
        best = None
        best_score = float('-inf')

        for (bi, to, at) in legal:
            score = 0
            old_h = game.board[cur[bi]]
            new_h = game.board[to]

            # Instant win
            if old_h == 2 and new_h == 3:
                return (bi, to, at)

            # Reward climbing
            score += (new_h - old_h) * 15

            # Block opponent's winning moves
            for op in opp:
                if game.board[op] == 2:
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            ar, ac = op[0] + dr, op[1] + dc
                            if (0 <= ar < 5 and 0 <= ac < 5 and
                                game.board[ar, ac] == 3 and
                                not game.is_cell_occupied(ar, ac)):
                                # Building here blocks their win
                                if abs(at[0] - ar) <= 1 and abs(at[1] - ac) <= 1:
                                    score += 100

            # Build near opponents (pressure)
            for op in opp:
                if abs(at[0] - op[0]) <= 1 and abs(at[1] - op[1]) <= 1:
                    score += 8

            # Prefer building higher
            score += game.board[at] * 3

            if score > best_score:
                best_score = score
                best = (bi, to, at)

        return best

    def save(self, path: str) -> None:
        pass

    def load(self, path: str) -> None:
        pass
