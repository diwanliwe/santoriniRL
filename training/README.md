# Training

This directory contains training scripts optimized for cloud GPU training on Modo.

## Scripts

- `train_alphazero.py`: Main AlphaZero training script
- `evaluate.py`: Model evaluation against baseline agents

## Quick Start

### Local Training (Testing)

```bash
# Quick test run (few iterations)
python training/train_alphazero.py \
    --iterations 5 \
    --games-per-iter 20 \
    --num-workers 4 \
    --simulations 32

# Check the output
ls checkpoints/
```

### Full Training (Local GPU)

```bash
python training/train_alphazero.py \
    --iterations 50 \
    --games-per-iter 200 \
    --num-workers 12 \
    --simulations 64 \
    --batch-size 1024
```

### Training on Modo

For cloud GPU training with maximum parallelism:

```bash
# Upload your code to Modo, then run:
modo run -- python training/train_alphazero.py \
    --iterations 100 \
    --games-per-iter 500 \
    --num-workers 24 \
    --simulations 128 \
    --batch-size 2048 \
    --save-every 10
```

## Configuration Options

| Flag | Default | Description |
|------|---------|-------------|
| `--iterations` | 50 | Training iterations |
| `--games-per-iter` | 200 | Self-play games per iteration |
| `--num-workers` | 12 | Parallel game workers |
| `--simulations` | 64 | MCTS simulations per move |
| `--batch-size` | 1024 | Training batch size |
| `--epochs` | 10 | Training epochs per iteration |
| `--lr` | 0.001 | Learning rate |
| `--num-filters` | 128 | CNN filter count |
| `--num-blocks` | 4 | Residual blocks |
| `--save-dir` | checkpoints | Checkpoint directory |
| `--save-every` | 5 | Save every N iterations |
| `--resume` | None | Resume from checkpoint |

## Parallelism Architecture

The training pipeline maximizes GPU utilization through:

1. **Multi-threaded self-play**: Multiple games run concurrently
2. **Batched GPU inference**: All workers share one inference server that batches predictions
3. **Adaptive batching**: Timeout adjusts based on load for optimal batch sizes

```
Worker 1 ──┐
Worker 2 ──┼──> BatchedInferenceServer ──> GPU (batched inference)
Worker N ──┘
```

## Evaluation

Evaluate a trained model against baseline agents:

```bash
python training/evaluate.py checkpoints/checkpoint_0050.pt --games 100
```

## Checkpoints

Checkpoints are saved as `.pt` files containing:
- Network weights
- Optimizer state
- Training metadata

To resume training:

```bash
python training/train_alphazero.py --resume checkpoints/checkpoint_0050.pt
```

## Training Log

A JSON log file (`training_log.json`) is saved in the checkpoint directory with metrics from each iteration:
- Win rates
- Loss values
- Games per second
- Buffer sizes
