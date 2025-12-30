#!/usr/bin/env python3
"""
Evaluate a trained AlphaZero agent.

Plays games against various opponents and reports win rates.

Usage:
    python evaluate.py checkpoints/checkpoint_0050.pt --games 100
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from santorini import SantoriniGame
from agents.base import RandomAgent, HeuristicAgent
from agents.alphazero import AlphaZeroAgent


def play_game(agent1, agent2, max_moves=200):
    """Play a game between two agents."""
    game = SantoriniGame()
    agents = [agent1, agent2]
    moves = 0

    while not game.is_terminal() and moves < max_moves:
        current_agent = agents[game.current_player]

        # Use temperature=0 for greedy play during evaluation
        move = current_agent.select_action(game, temperature=0)

        if move is None or not game.make_move(move):
            break

        moves += 1

    return game.get_winner(), moves


def evaluate_against(agent, opponent, opponent_name, num_games=100, agent_plays_first=True):
    """Evaluate agent against an opponent."""
    wins = 0
    losses = 0
    draws = 0
    total_moves = 0

    for i in range(num_games):
        if agent_plays_first:
            winner, moves = play_game(agent, opponent)
            if winner == 0:
                wins += 1
            elif winner == 1:
                losses += 1
            else:
                draws += 1
        else:
            winner, moves = play_game(opponent, agent)
            if winner == 1:
                wins += 1
            elif winner == 0:
                losses += 1
            else:
                draws += 1

        total_moves += moves

    win_rate = wins / num_games * 100
    avg_moves = total_moves / num_games

    print(f"  vs {opponent_name} ({'first' if agent_plays_first else 'second'}): "
          f"W={wins} L={losses} D={draws} ({win_rate:.1f}% win rate, "
          f"avg {avg_moves:.1f} moves)")

    return wins, losses, draws


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained agent")
    parser.add_argument("checkpoint", type=str, help="Path to checkpoint")
    parser.add_argument("--games", type=int, default=50, help="Games per opponent")
    parser.add_argument("--simulations", type=int, default=64, help="MCTS simulations")
    args = parser.parse_args()

    print(f"Loading agent from {args.checkpoint}...")
    agent = AlphaZeroAgent(simulations=args.simulations)
    agent.load(args.checkpoint)
    print(f"Agent loaded (device: {agent.device})")
    print()

    print(f"Evaluating with {args.games} games per opponent...")
    print()

    # Create opponents
    random_agent = RandomAgent()
    heuristic_agent = HeuristicAgent()

    total_wins = 0
    total_games = 0

    # Evaluate against random
    print("Against Random Agent:")
    w1, _, _ = evaluate_against(agent, random_agent, "Random", args.games, True)
    w2, _, _ = evaluate_against(agent, random_agent, "Random", args.games, False)
    total_wins += w1 + w2
    total_games += args.games * 2

    print()

    # Evaluate against heuristic
    print("Against Heuristic Agent:")
    w1, _, _ = evaluate_against(agent, heuristic_agent, "Heuristic", args.games, True)
    w2, _, _ = evaluate_against(agent, heuristic_agent, "Heuristic", args.games, False)
    total_wins += w1 + w2
    total_games += args.games * 2

    print()
    print(f"Overall: {total_wins}/{total_games} wins ({total_wins/total_games*100:.1f}%)")

    agent.shutdown()


if __name__ == "__main__":
    main()
