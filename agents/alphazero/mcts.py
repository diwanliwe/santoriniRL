"""
Monte Carlo Tree Search (MCTS) with PUCT for AlphaZero.

This implements the search algorithm used in AlphaZero:
- PUCT (Predictor + Upper Confidence bounds for Trees) for selection
- Neural network for leaf evaluation and prior probabilities
- Dirichlet noise at root for exploration during training
"""

import math
import numpy as np
from typing import Optional, Dict, Tuple, Callable
from santorini import SantoriniGame

from .encoding import (
    ACTION_SIZE,
    decode_action,
    get_legal_action_mask
)


class MCTSNode:
    """
    A node in the MCTS search tree.

    Each node represents a game state and tracks:
    - Visit count N
    - Total value W
    - Prior probability P (from neural network)
    - Children for each explored action
    """

    __slots__ = ['state', 'parent', 'action_taken', 'children',
                 'N', 'W', 'P', 'is_expanded']

    def __init__(
        self,
        state: SantoriniGame,
        parent: Optional['MCTSNode'] = None,
        action_taken: Optional[int] = None,
        prior: float = 0.0
    ):
        """
        Initialize a new MCTS node.

        Args:
            state: Game state at this node
            parent: Parent node (None for root)
            action_taken: Action index that led to this node
            prior: Prior probability from neural network
        """
        self.state = state
        self.parent = parent
        self.action_taken = action_taken
        self.children: Dict[int, MCTSNode] = {}
        self.N = 0       # Visit count
        self.W = 0.0     # Total value
        self.P = prior   # Prior probability
        self.is_expanded = False

    @property
    def Q(self) -> float:
        """Mean action value."""
        return 0.0 if self.N == 0 else self.W / self.N

    def ucb_score(self, c_puct: float, parent_visits: int) -> float:
        """
        Calculate UCB score for node selection.

        Uses PUCT formula: Q(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))

        Args:
            c_puct: Exploration constant
            parent_visits: Visit count of parent node

        Returns:
            UCB score for this node
        """
        exploration = c_puct * self.P * math.sqrt(parent_visits) / (1 + self.N)
        return self.Q + exploration

    def select_child(self, c_puct: float) -> 'MCTSNode':
        """
        Select child with highest UCB score.

        Args:
            c_puct: Exploration constant

        Returns:
            Best child node
        """
        return max(
            self.children.values(),
            key=lambda child: child.ucb_score(c_puct, self.N)
        )

    def expand(
        self,
        policy_probs: np.ndarray,
        legal_mask: np.ndarray
    ) -> None:
        """
        Expand node by creating children for all legal actions.

        Args:
            policy_probs: Policy probabilities from neural network (128,)
            legal_mask: Boolean mask of legal actions (128,)
        """
        self.is_expanded = True

        # Get legal action indices
        legal_indices = np.where(legal_mask)[0]
        if len(legal_indices) == 0:
            return

        # Normalize priors over legal actions
        priors = policy_probs[legal_indices]
        prior_sum = priors.sum()
        if prior_sum <= 0:
            priors = np.ones_like(priors) / len(priors)
        else:
            priors = priors / prior_sum

        # Create child nodes
        builders = self.state.builders[self.state.current_player]
        for action_idx, prior in zip(legal_indices, priors):
            move = decode_action(action_idx, builders)
            if move is None:
                continue

            child_state = self.state.copy()
            if child_state.make_move(move):
                self.children[action_idx] = MCTSNode(
                    state=child_state,
                    parent=self,
                    action_taken=action_idx,
                    prior=prior
                )

    def backup(self, value: float) -> None:
        """
        Backpropagate value up the tree.

        Value is negated at each level because players alternate.

        Args:
            value: Value to backpropagate (from current player's perspective)
        """
        self.N += 1
        self.W += value

        if self.parent is not None:
            # Negate value for opponent's perspective
            self.parent.backup(-value)

    def get_visit_distribution(self, temperature: float = 1.0) -> np.ndarray:
        """
        Get action probability distribution based on visit counts.

        Args:
            temperature: Temperature for controlling exploration
                        0 = greedy (pick most visited)
                        1 = proportional to visits
                        >1 = more uniform

        Returns:
            Probability distribution over actions (128,)
        """
        visits = np.zeros(ACTION_SIZE, dtype=np.float32)

        for action_idx, child in self.children.items():
            visits[action_idx] = child.N

        if visits.sum() == 0:
            return visits

        if temperature == 0:
            # Greedy: one-hot at best action
            best_action = np.argmax(visits)
            result = np.zeros_like(visits)
            result[best_action] = 1.0
            return result

        # Apply temperature
        visits = visits ** (1.0 / temperature)
        return visits / visits.sum()


class MCTS:
    """
    Monte Carlo Tree Search with neural network guidance.

    Features:
    - PUCT selection formula
    - Neural network for leaf evaluation and priors
    - Dirichlet noise at root for exploration
    - Legal-only action masking
    """

    def __init__(
        self,
        predict_fn: Callable[[np.ndarray], Tuple[np.ndarray, float]],
        simulations: int = 64,
        c_puct: float = 1.4,
        dirichlet_alpha: float = 0.3,
        noise_fraction: float = 0.25
    ):
        """
        Initialize MCTS.

        Args:
            predict_fn: Function that takes state tensor and returns (policy, value)
            simulations: Number of MCTS simulations per search
            c_puct: Exploration constant for PUCT
            dirichlet_alpha: Alpha parameter for Dirichlet noise
            noise_fraction: Fraction of noise to add to root priors
        """
        self.predict_fn = predict_fn
        self.simulations = simulations
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.noise_fraction = noise_fraction

    def search(
        self,
        game: SantoriniGame,
        temperature: float = 1.0,
        add_noise: bool = True
    ) -> np.ndarray:
        """
        Run MCTS search from the current game state.

        Args:
            game: Current game state
            temperature: Temperature for final action selection
            add_noise: Whether to add Dirichlet noise at root

        Returns:
            Action probability distribution (128,)
        """
        # Create root node
        root = MCTSNode(game.copy())

        # Get initial policy and value
        state_tensor = game.get_state_tensor()
        policy, _ = self.predict_fn(state_tensor)
        legal_mask = get_legal_action_mask(game)

        # Apply Dirichlet noise to root (only on legal actions)
        if add_noise:
            policy = self._add_dirichlet_noise(policy, legal_mask)

        # Expand root
        root.expand(policy, legal_mask)

        # Run simulations
        for _ in range(self.simulations):
            self._simulate(root)

        return root.get_visit_distribution(temperature)

    def _add_dirichlet_noise(
        self,
        policy: np.ndarray,
        legal_mask: np.ndarray
    ) -> np.ndarray:
        """Add Dirichlet noise only to legal actions."""
        legal_indices = np.where(legal_mask)[0]
        if len(legal_indices) == 0:
            return policy

        # Extract and normalize priors for legal actions
        legal_priors = policy[legal_indices]
        prior_sum = legal_priors.sum()
        if prior_sum <= 0:
            legal_priors = np.ones_like(legal_priors) / len(legal_priors)
        else:
            legal_priors = legal_priors / prior_sum

        # Add Dirichlet noise
        noise = np.random.dirichlet([self.dirichlet_alpha] * len(legal_indices))
        noisy_priors = ((1 - self.noise_fraction) * legal_priors +
                        self.noise_fraction * noise)
        noisy_priors = noisy_priors / noisy_priors.sum()

        # Put back into full policy
        result = np.zeros_like(policy)
        result[legal_indices] = noisy_priors
        return result

    def _simulate(self, root: MCTSNode) -> None:
        """Run a single MCTS simulation."""
        node = root

        # Selection: traverse tree to leaf
        while node.is_expanded and not node.state.is_terminal() and node.children:
            node = node.select_child(self.c_puct)

        # Check for terminal state
        if node.state.is_terminal():
            winner = node.state.get_winner()
            if winner is None:
                value = 0.0
            else:
                # Value from perspective of player to move at this node
                value = 1.0 if winner == node.state.current_player else -1.0
            node.backup(value)
            return

        # Expansion and evaluation
        state_tensor = node.state.get_state_tensor()
        policy, value = self.predict_fn(state_tensor)
        legal_mask = get_legal_action_mask(node.state)

        node.expand(policy, legal_mask)
        node.backup(value)
