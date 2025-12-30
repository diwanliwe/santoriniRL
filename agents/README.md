# Agents

This directory will contain RL agent implementations for Santorini.

## Planned Agents

- **DQN**: Deep Q-Network agent
- **MCTS**: Monte Carlo Tree Search agent
- **AlphaZero**: Neural MCTS agent
- **PPO**: Proximal Policy Optimization agent (optional)

## Structure

Each agent should implement a common interface:

```python
class Agent:
    def get_action(self, game_state, legal_moves):
        """Select an action given game state."""
        pass

    def train(self, *args, **kwargs):
        """Train the agent."""
        pass

    def save(self, path):
        """Save agent to disk."""
        pass

    def load(self, path):
        """Load agent from disk."""
        pass
```
