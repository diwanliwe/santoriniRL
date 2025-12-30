"""
Agents for playing Santorini.

Available agents:
- RandomAgent: Random move selection
- HeuristicAgent: Rule-based agent
- AlphaZeroAgent: Neural network + MCTS (requires torch)
"""

from .base import BaseAgent, RandomAgent, HeuristicAgent

__all__ = [
    "BaseAgent",
    "RandomAgent",
    "HeuristicAgent",
]

# Lazy import for AlphaZero (requires torch)
def __getattr__(name):
    if name == "AlphaZeroAgent":
        from .alphazero import AlphaZeroAgent
        return AlphaZeroAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
