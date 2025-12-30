"""
AlphaZero agent for Santorini.

This module provides the main agent class that combines:
- Neural network for policy and value prediction
- Batched inference server for efficient GPU usage
- MCTS for action selection
- Training with experience replay
"""

import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque
from typing import Tuple, List, Optional, Dict, Any
from pathlib import Path

from santorini import SantoriniGame
from agents.base import BaseAgent

from .network import AlphaZeroNetwork, create_network
from .inference import BatchedInferenceServer
from .mcts import MCTS
from .encoding import (
    ACTION_SIZE,
    decode_action,
    get_legal_action_mask,
    action_to_move
)


class AlphaZeroAgent(BaseAgent):
    """
    AlphaZero agent for Santorini.

    Combines a neural network with MCTS to select actions and learns
    from self-play experience.

    Features:
    - GPU-accelerated neural network with batched inference
    - MCTS with PUCT and Dirichlet exploration
    - Experience replay buffer for training
    - Mixed precision training (AMP) on CUDA
    - Checkpointing and model saving
    """

    def __init__(
        self,
        simulations: int = 64,
        c_puct: float = 1.4,
        dirichlet_alpha: float = 0.3,
        noise_fraction: float = 0.25,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        buffer_size: int = 100_000,
        num_filters: int = 128,
        num_residual_blocks: int = 4,
        device: str = "auto"
    ):
        """
        Initialize AlphaZero agent.

        Args:
            simulations: Number of MCTS simulations per move
            c_puct: PUCT exploration constant
            dirichlet_alpha: Dirichlet noise parameter
            noise_fraction: Fraction of Dirichlet noise to add
            learning_rate: Learning rate for training
            weight_decay: L2 regularization
            buffer_size: Size of experience replay buffer
            num_filters: Number of CNN filters
            num_residual_blocks: Number of residual blocks
            device: "auto", "cuda", "mps", or "cpu"
        """
        # Create network
        self.network, self.device = create_network(
            num_filters=num_filters,
            num_residual_blocks=num_residual_blocks,
            device=device
        )

        # Optimizer
        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Mixed precision training (CUDA only)
        self.use_amp = (self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None

        # Batched inference server
        self.inference_server = BatchedInferenceServer(
            model=self.network,
            device=self.device,
            max_batch_size=256,
            target_batch_size=64
        )
        self.inference_server.start()

        # MCTS
        self.mcts = MCTS(
            predict_fn=self.inference_server.predict,
            simulations=simulations,
            c_puct=c_puct,
            dirichlet_alpha=dirichlet_alpha,
            noise_fraction=noise_fraction
        )

        # Experience replay buffer: (state, policy, value)
        self.buffer: deque = deque(maxlen=buffer_size)

        # Store hyperparameters
        self.simulations = simulations
        self.learning_rate = learning_rate

    def select_action(
        self,
        game: SantoriniGame,
        temperature: float = 1.0
    ) -> Optional[Tuple[int, Tuple[int, int], Tuple[int, int]]]:
        """
        Select an action using MCTS.

        Args:
            game: Current game state
            temperature: Exploration temperature

        Returns:
            Action tuple (builder_idx, move_to, build_at) or None if no legal moves
        """
        move, _ = self.select_action_with_policy(game, temperature)
        return move

    def select_action_with_policy(
        self,
        game: SantoriniGame,
        temperature: float = 1.0,
        add_noise: bool = True
    ) -> Tuple[Optional[Tuple[int, Tuple[int, int], Tuple[int, int]]], np.ndarray]:
        """
        Select an action and return the MCTS visit distribution.

        This is used during training to collect policy targets.

        Args:
            game: Current game state
            temperature: Exploration temperature
            add_noise: Whether to add Dirichlet noise (for training)

        Returns:
            Tuple of (action, policy_distribution)
        """
        # Get MCTS visit distribution
        visit_dist = self.mcts.search(
            game,
            temperature=temperature,
            add_noise=add_noise
        )

        # Get legal mask
        legal_mask = get_legal_action_mask(game)

        if legal_mask.sum() == 0:
            return None, visit_dist

        # Mask and renormalize
        masked_dist = visit_dist * legal_mask
        if masked_dist.sum() == 0:
            # Fallback: uniform over legal actions
            legal_indices = np.where(legal_mask)[0]
            action_idx = int(np.random.choice(legal_indices))
        elif temperature == 0:
            # Greedy
            action_idx = int(np.argmax(masked_dist))
        else:
            # Sample from distribution
            masked_dist = masked_dist / masked_dist.sum()
            action_idx = int(np.random.choice(ACTION_SIZE, p=masked_dist))

        # Decode action
        builders = game.builders[game.current_player]
        move = decode_action(action_idx, builders)

        # Safety fallback
        if move is None or move not in game.get_legal_moves():
            legal_moves = game.get_legal_moves()
            move = random.choice(legal_moves) if legal_moves else None

        return move, visit_dist

    def add_experience(
        self,
        state: np.ndarray,
        policy: np.ndarray,
        value: float
    ) -> None:
        """
        Add a training example to the replay buffer.

        Args:
            state: Game state tensor (5, 5, 9)
            policy: MCTS visit distribution (128,)
            value: Game outcome from this player's perspective (-1, 0, or 1)
        """
        self.buffer.append((state, policy, value))

    def train_step(
        self,
        batch_size: int = 512,
        epochs: int = 10
    ) -> List[float]:
        """
        Train the network on a batch of experiences.

        Args:
            batch_size: Number of samples per batch
            epochs: Number of training epochs

        Returns:
            List of loss values for each epoch
        """
        if len(self.buffer) < batch_size:
            return []

        self.network.train()
        losses = []

        for _ in range(epochs):
            # Sample batch
            batch = random.sample(self.buffer, batch_size)
            states, policies, values = zip(*batch)

            # Convert to tensors
            states_t = torch.from_numpy(np.array(states)).float().to(self.device)
            policies_t = torch.from_numpy(np.array(policies)).float().to(self.device)
            values_t = torch.from_numpy(np.array(values)).float().to(self.device)

            # Forward pass
            self.optimizer.zero_grad(set_to_none=True)

            if self.use_amp:
                with torch.amp.autocast("cuda"):
                    loss = self._compute_loss(states_t, policies_t, values_t)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss = self._compute_loss(states_t, policies_t, values_t)
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
                self.optimizer.step()

            losses.append(float(loss.detach().cpu()))

        return losses

    def _compute_loss(
        self,
        states: torch.Tensor,
        target_policies: torch.Tensor,
        target_values: torch.Tensor
    ) -> torch.Tensor:
        """Compute combined policy and value loss with entropy regularization."""
        logits, pred_values = self.network(states)

        # Policy loss (cross-entropy)
        log_probs = F.log_softmax(logits, dim=1)
        policy_loss = -(target_policies * log_probs).sum(dim=1).mean()

        # Value loss (MSE)
        value_loss = F.mse_loss(pred_values.squeeze(), target_values)

        # Entropy bonus (encourages exploration)
        probs = F.softmax(logits, dim=1)
        entropy = -(probs * log_probs).sum(dim=1).mean()

        # Combined loss
        total_loss = policy_loss + value_loss - 0.01 * entropy

        return total_loss

    def save(self, path: str) -> None:
        """
        Save agent to disk.

        Args:
            path: Path to save checkpoint
        """
        checkpoint = {
            'network_state': self.network.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'buffer_size': len(self.buffer),
            'simulations': self.simulations,
            'learning_rate': self.learning_rate,
        }

        if self.scaler is not None:
            checkpoint['scaler_state'] = self.scaler.state_dict()

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)

    def load(self, path: str) -> None:
        """
        Load agent from disk.

        Args:
            path: Path to checkpoint
        """
        checkpoint = torch.load(path, map_location=self.device)

        self.network.load_state_dict(checkpoint['network_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])

        if self.scaler is not None and 'scaler_state' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state'])

    def get_buffer_size(self) -> int:
        """Get current replay buffer size."""
        return len(self.buffer)

    def get_inference_stats(self) -> str:
        """Get inference server statistics."""
        return str(self.inference_server.get_stats())

    def shutdown(self) -> None:
        """Clean shutdown of inference server."""
        self.inference_server.stop()

    def __del__(self):
        """Ensure inference server is stopped."""
        try:
            self.inference_server.stop()
        except:
            pass
