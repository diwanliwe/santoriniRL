# Santorini RL Agent

A reinforcement learning agent for playing the board game Santorini, designed for distributed training on cloud GPUs (Modo).

## Project Structure

```
santorini/
├── santorini/          # Game engine implementation
│   ├── __init__.py
│   ├── game.py        # Core SantoriniGame class
│   └── utils.py       # Helper functions
├── agents/            # RL agent implementations (coming soon)
├── training/          # Training scripts for cloud GPUs
├── tests/            # Unit tests
├── requirements.txt
└── README.md
```

## Game Rules

Santorini is a two-player abstract strategy game:

- **Board**: 5×5 grid
- **Players**: 2 players, each controlling 2 builders
- **Turn**: Move one builder to an adjacent cell, then build on an adjacent cell
- **Buildings**: Can build levels 1-3, then a dome (level 4)
- **Movement**: Can move to adjacent cells (including diagonals), up to 1 level higher
- **Win Condition**: Move a builder from level 2 to level 3, OR opponent has no legal moves

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Playing a Random Game

```python
from santorini import SantoriniGame
from santorini.utils import play_random_game

# Play a random game
game = play_random_game(verbose=True)
```

### Using the Game Engine

```python
from santorini import SantoriniGame

# Create a new game
game = SantoriniGame()

# Get legal moves
moves = game.get_legal_moves()

# Make a move (builder_index, move_to, build_at)
game.make_move(moves[0])

# Check game state
if game.is_terminal():
    winner = game.get_winner()
    print(f"Player {winner} wins!")

# Get neural network representation
state_tensor = game.get_state_tensor()  # Shape: (5, 5, 9)
```

## Testing

```bash
pytest tests/ -v
```

## Development Roadmap

- [x] Implement core Santorini game engine
- [ ] Implement DQN agent
- [ ] Implement MCTS agent
- [ ] Implement AlphaZero agent
- [ ] Set up distributed training for Modo
- [ ] Benchmarking and evaluation

## License

MIT
