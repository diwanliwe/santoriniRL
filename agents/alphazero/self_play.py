"""
Parallel self-play for AlphaZero training.

This module provides utilities for running many self-play games in parallel
to generate training data efficiently.

Key features:
- Multi-threaded game generation (threads share batched inference server)
- Configurable opponent mixing (self-play, heuristic, random)
- Temperature scheduling for exploration
- Progress tracking and statistics
"""

import time
import random
import threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Callable
from queue import Queue

from santorini import SantoriniGame
from agents.base import HeuristicAgent, RandomAgent
from .agent import AlphaZeroAgent
from .mcts import MCTS
from .encoding import get_legal_action_mask


@dataclass
class GameResult:
    """Result of a single self-play game."""
    winner: Optional[int]
    num_moves: int
    trajectory: List[Tuple[np.ndarray, np.ndarray, int]]  # (state, policy, player)


@dataclass
class SelfPlayStats:
    """Statistics from a batch of self-play games."""
    num_games: int = 0
    total_moves: int = 0
    player0_wins: int = 0
    player1_wins: int = 0
    draws: int = 0
    avg_game_length: float = 0.0
    examples_generated: int = 0
    elapsed_time: float = 0.0
    games_per_second: float = 0.0

    def __str__(self) -> str:
        return (
            f"Games={self.num_games}, "
            f"Moves={self.total_moves}, "
            f"P0Wins={self.player0_wins}, "
            f"P1Wins={self.player1_wins}, "
            f"AvgLen={self.avg_game_length:.1f}, "
            f"Examples={self.examples_generated}, "
            f"Speed={self.games_per_second:.1f} games/s"
        )


def play_single_game(
    agent: AlphaZeroAgent,
    temperature: float = 1.0,
    opponent: Optional[str] = None,
    max_moves: int = 200
) -> GameResult:
    """
    Play a single self-play game.

    Args:
        agent: AlphaZero agent
        temperature: Exploration temperature
        opponent: Opponent type ("heuristic", "random", or None for self-play)
        max_moves: Maximum moves before draw

    Returns:
        GameResult with trajectory
    """
    game = SantoriniGame()
    trajectory = []
    moves = 0

    # Create opponent if specified
    opp_agent = None
    if opponent == "heuristic":
        opp_agent = HeuristicAgent()
    elif opponent == "random":
        opp_agent = RandomAgent()

    while not game.is_terminal() and moves < max_moves:
        state = game.get_state_tensor()
        current_player = game.current_player

        # Decide which agent plays
        if opp_agent is not None and current_player == 1:
            # Opponent's turn
            move = opp_agent.select_action(game)
            # Still record trajectory for learning
            policy = np.zeros(128, dtype=np.float32)
            mask = get_legal_action_mask(game)
            if mask.sum() > 0:
                policy[mask] = 1.0 / mask.sum()
        else:
            # Agent's turn with MCTS
            move, policy = agent.select_action_with_policy(
                game,
                temperature=temperature,
                add_noise=(temperature > 0)
            )

        if move is None:
            break

        # Record trajectory
        trajectory.append((state, policy, current_player))

        # Make move
        if not game.make_move(move):
            break

        moves += 1

    return GameResult(
        winner=game.get_winner(),
        num_moves=moves,
        trajectory=trajectory
    )


def _worker_play_games(
    agent: AlphaZeroAgent,
    num_games: int,
    temperature: float,
    opponent_mix: dict,
    results_queue: Queue,
    worker_id: int
) -> None:
    """Worker function that plays multiple games."""
    for _ in range(num_games):
        # Select opponent type based on mix
        r = random.random()
        if r < opponent_mix.get("self", 0.5):
            opponent = None
        elif r < opponent_mix.get("self", 0.5) + opponent_mix.get("heuristic", 0.3):
            opponent = "heuristic"
        else:
            opponent = "random"

        result = play_single_game(agent, temperature, opponent)
        results_queue.put(result)


def run_parallel_self_play(
    agent: AlphaZeroAgent,
    num_games: int,
    num_workers: int = 8,
    temperature: float = 1.0,
    opponent_mix: Optional[dict] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None
) -> Tuple[SelfPlayStats, List[GameResult]]:
    """
    Run self-play games in parallel using multiple threads.

    All workers share the same batched inference server, which efficiently
    batches GPU predictions across all concurrent games.

    Args:
        agent: AlphaZero agent
        num_games: Total number of games to play
        num_workers: Number of parallel workers
        temperature: Exploration temperature
        opponent_mix: Dict with "self", "heuristic", "random" probabilities
        progress_callback: Optional callback(completed, total) for progress

    Returns:
        Tuple of (statistics, list of game results)
    """
    if opponent_mix is None:
        opponent_mix = {"self": 0.5, "heuristic": 0.3, "random": 0.2}

    results_queue: Queue = Queue()
    results: List[GameResult] = []

    start_time = time.time()

    # Distribute games across workers
    games_per_worker = num_games // num_workers
    extra_games = num_games % num_workers

    threads = []
    for i in range(num_workers):
        n = games_per_worker + (1 if i < extra_games else 0)
        if n > 0:
            t = threading.Thread(
                target=_worker_play_games,
                args=(agent, n, temperature, opponent_mix, results_queue, i),
                daemon=True
            )
            threads.append(t)
            t.start()

    # Collect results
    completed = 0
    while completed < num_games:
        result = results_queue.get()
        results.append(result)
        completed += 1

        if progress_callback is not None:
            progress_callback(completed, num_games)

    # Wait for all threads
    for t in threads:
        t.join()

    elapsed = time.time() - start_time

    # Compute statistics
    stats = SelfPlayStats(
        num_games=len(results),
        total_moves=sum(r.num_moves for r in results),
        player0_wins=sum(1 for r in results if r.winner == 0),
        player1_wins=sum(1 for r in results if r.winner == 1),
        draws=sum(1 for r in results if r.winner is None),
        examples_generated=sum(len(r.trajectory) for r in results),
        elapsed_time=elapsed,
    )
    stats.avg_game_length = stats.total_moves / max(1, stats.num_games)
    stats.games_per_second = stats.num_games / max(0.001, elapsed)

    return stats, results


def add_game_results_to_buffer(
    agent: AlphaZeroAgent,
    results: List[GameResult]
) -> int:
    """
    Add game trajectories to agent's replay buffer.

    Args:
        agent: AlphaZero agent
        results: List of game results

    Returns:
        Number of examples added
    """
    count = 0
    for result in results:
        winner = result.winner
        for state, policy, player in result.trajectory:
            # Value from this player's perspective
            if winner is None:
                value = 0.0
            elif winner == player:
                value = 1.0
            else:
                value = -1.0

            agent.add_experience(state, policy, value)
            count += 1

    return count


class SelfPlayManager:
    """
    Manager for running self-play training iterations.

    Handles:
    - Parallel game generation
    - Temperature scheduling
    - Progress tracking
    - Statistics aggregation
    """

    def __init__(
        self,
        agent: AlphaZeroAgent,
        num_workers: int = 8,
        games_per_iteration: int = 100,
        initial_temperature: float = 1.0,
        final_temperature: float = 0.2,
        temperature_decay_iterations: int = 20,
        opponent_mix: Optional[dict] = None
    ):
        """
        Initialize self-play manager.

        Args:
            agent: AlphaZero agent
            num_workers: Number of parallel workers
            games_per_iteration: Games to play per iteration
            initial_temperature: Starting temperature
            final_temperature: Final temperature
            temperature_decay_iterations: Iterations to decay temperature
            opponent_mix: Opponent type probabilities
        """
        self.agent = agent
        self.num_workers = num_workers
        self.games_per_iteration = games_per_iteration
        self.initial_temperature = initial_temperature
        self.final_temperature = final_temperature
        self.temperature_decay_iterations = temperature_decay_iterations
        self.opponent_mix = opponent_mix or {"self": 0.5, "heuristic": 0.3, "random": 0.2}

        self.iteration = 0
        self.total_games = 0
        self.total_examples = 0

    def get_temperature(self) -> float:
        """Get current temperature based on iteration."""
        if self.iteration >= self.temperature_decay_iterations:
            return self.final_temperature

        progress = self.iteration / self.temperature_decay_iterations
        return (self.initial_temperature +
                (self.final_temperature - self.initial_temperature) * progress)

    def run_iteration(
        self,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> SelfPlayStats:
        """
        Run one self-play iteration.

        Returns:
            Statistics from this iteration
        """
        temperature = self.get_temperature()

        stats, results = run_parallel_self_play(
            agent=self.agent,
            num_games=self.games_per_iteration,
            num_workers=self.num_workers,
            temperature=temperature,
            opponent_mix=self.opponent_mix,
            progress_callback=progress_callback
        )

        # Add to buffer
        num_added = add_game_results_to_buffer(self.agent, results)
        stats.examples_generated = num_added

        # Update counters
        self.iteration += 1
        self.total_games += stats.num_games
        self.total_examples += num_added

        return stats

    def get_total_stats(self) -> dict:
        """Get cumulative statistics."""
        return {
            "iteration": self.iteration,
            "total_games": self.total_games,
            "total_examples": self.total_examples,
            "current_temperature": self.get_temperature(),
            "buffer_size": self.agent.get_buffer_size()
        }
