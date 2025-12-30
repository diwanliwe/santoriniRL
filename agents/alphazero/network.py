"""
Neural network architecture for AlphaZero.

The network takes a game state tensor (5x5x9) and outputs:
- Policy: probability distribution over 128 actions
- Value: estimated game outcome (-1 to 1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from .encoding import ACTION_SIZE


class ResidualBlock(nn.Module):
    """Residual block with GroupNorm for stable training with small batches."""

    def __init__(self, channels: int, num_groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(num_groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(num_groups, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(self.gn1(self.conv1(x)))
        x = self.gn2(self.conv2(x))
        x = F.relu(x + residual)
        return x


class AlphaZeroNetwork(nn.Module):
    """
    AlphaZero-style neural network for Santorini.

    Architecture:
    - Initial convolution to expand channels
    - Stack of residual blocks
    - Separate policy and value heads

    Uses GroupNorm instead of BatchNorm for:
    - Stable training with small/variable batch sizes
    - Better performance with batched inference
    """

    def __init__(
        self,
        input_channels: int = 9,
        num_filters: int = 128,
        num_residual_blocks: int = 4,
        action_size: int = ACTION_SIZE,
        dropout: float = 0.3
    ):
        super().__init__()

        self.input_channels = input_channels
        self.num_filters = num_filters
        self.action_size = action_size

        # Initial convolution
        self.conv_initial = nn.Conv2d(input_channels, num_filters, 3, padding=1, bias=False)
        self.gn_initial = nn.GroupNorm(8, num_filters)

        # Residual tower
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(num_filters) for _ in range(num_residual_blocks)
        ])

        # Policy head
        self.policy_conv = nn.Conv2d(num_filters, 32, 1, bias=False)
        self.policy_gn = nn.GroupNorm(4, 32)
        self.policy_fc = nn.Linear(32 * 5 * 5, action_size)

        # Value head
        self.value_conv = nn.Conv2d(num_filters, 16, 1, bias=False)
        self.value_gn = nn.GroupNorm(2, 16)
        self.value_fc1 = nn.Linear(16 * 5 * 5, 128)
        self.value_fc2 = nn.Linear(128, 1)

        self.dropout = nn.Dropout(dropout)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize network weights using He initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, 5, 5, 9) - HWC format from game

        Returns:
            policy_logits: Shape (batch, 128) - raw logits for action distribution
            value: Shape (batch, 1) - estimated value in [-1, 1]
        """
        # Convert from HWC to CHW format
        x = x.permute(0, 3, 1, 2)

        # Initial convolution
        x = F.relu(self.gn_initial(self.conv_initial(x)))

        # Residual tower
        for block in self.residual_blocks:
            x = block(x)

        # Policy head
        p = F.relu(self.policy_gn(self.policy_conv(x)))
        p = p.reshape(p.size(0), -1)
        policy_logits = self.policy_fc(p)

        # Value head
        v = F.relu(self.value_gn(self.value_conv(x)))
        v = v.reshape(v.size(0), -1)
        v = self.dropout(F.relu(self.value_fc1(v)))
        value = torch.tanh(self.value_fc2(v))

        return policy_logits, value

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get policy probabilities and value (inference mode).

        Args:
            x: Input tensor of shape (batch, 5, 5, 9)

        Returns:
            policy_probs: Softmax probabilities over actions
            value: Estimated value
        """
        self.eval()
        with torch.no_grad():
            logits, value = self.forward(x)
            probs = F.softmax(logits, dim=1)
        return probs, value


def create_network(
    num_filters: int = 128,
    num_residual_blocks: int = 4,
    dropout: float = 0.3,
    device: str = "auto"
) -> Tuple[AlphaZeroNetwork, torch.device]:
    """
    Factory function to create network on appropriate device.

    Args:
        num_filters: Number of convolutional filters
        num_residual_blocks: Number of residual blocks
        dropout: Dropout rate for value head
        device: "auto", "cuda", "mps", or "cpu"

    Returns:
        Tuple of (network, device)
    """
    if device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device)

    network = AlphaZeroNetwork(
        num_filters=num_filters,
        num_residual_blocks=num_residual_blocks,
        dropout=dropout
    ).to(device)

    return network, device
