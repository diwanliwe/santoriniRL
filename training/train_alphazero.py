#!/usr/bin/env python3
"""
AlphaZero training script for Santorini.

Designed for running on cloud GPUs (Modo) with:
- Checkpoint saving/resuming
- Progress logging
- Configurable hyperparameters
- Multi-threaded self-play for maximum GPU utilization

Usage:
    python train_alphazero.py --iterations 100 --games-per-iter 200 --num-workers 16

For Modo:
    modo run -- python train_alphazero.py --iterations 100 --games-per-iter 500 --num-workers 24
"""

import argparse
import json
import time
import sys
from datetime import datetime
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

from agents.alphazero import AlphaZeroAgent, SelfPlayManager


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train AlphaZero agent for Santorini"
    )

    # Training iterations
    parser.add_argument(
        "--iterations", type=int, default=50,
        help="Number of training iterations"
    )
    parser.add_argument(
        "--games-per-iter", type=int, default=200,
        help="Self-play games per iteration"
    )

    # Parallelism
    parser.add_argument(
        "--num-workers", type=int, default=12,
        help="Number of parallel self-play workers"
    )

    # MCTS
    parser.add_argument(
        "--simulations", type=int, default=64,
        help="MCTS simulations per move"
    )
    parser.add_argument(
        "--c-puct", type=float, default=1.4,
        help="PUCT exploration constant"
    )

    # Network
    parser.add_argument(
        "--num-filters", type=int, default=128,
        help="CNN filter count"
    )
    parser.add_argument(
        "--num-blocks", type=int, default=4,
        help="Residual block count"
    )

    # Training
    parser.add_argument(
        "--batch-size", type=int, default=1024,
        help="Training batch size"
    )
    parser.add_argument(
        "--epochs", type=int, default=10,
        help="Training epochs per iteration"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3,
        help="Learning rate"
    )

    # Temperature scheduling
    parser.add_argument(
        "--initial-temp", type=float, default=1.0,
        help="Initial exploration temperature"
    )
    parser.add_argument(
        "--final-temp", type=float, default=0.2,
        help="Final exploration temperature"
    )
    parser.add_argument(
        "--temp-decay-iters", type=int, default=20,
        help="Iterations to decay temperature"
    )

    # Checkpointing
    parser.add_argument(
        "--save-dir", type=str, default="checkpoints",
        help="Directory to save checkpoints"
    )
    parser.add_argument(
        "--save-every", type=int, default=5,
        help="Save checkpoint every N iterations"
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume from"
    )

    # Opponent mix
    parser.add_argument(
        "--self-play-ratio", type=float, default=0.5,
        help="Fraction of games that are pure self-play"
    )
    parser.add_argument(
        "--heuristic-ratio", type=float, default=0.3,
        help="Fraction of games against heuristic opponent"
    )

    return parser.parse_args()


def create_progress_callback(pbar):
    """Create a progress callback for tqdm."""
    def callback(completed, total):
        pbar.update(1)
    return callback


def main():
    args = parse_args()

    print("=" * 60)
    print("SANTORINI ALPHAZERO TRAINING")
    print("=" * 60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Print configuration
    print("Configuration:")
    print(f"  Iterations: {args.iterations}")
    print(f"  Games/iter: {args.games_per_iter}")
    print(f"  Workers: {args.num_workers}")
    print(f"  MCTS sims: {args.simulations}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Network: {args.num_filters} filters, {args.num_blocks} blocks")
    print()

    # Create save directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Create agent
    print("Creating agent...", end=" ", flush=True)
    agent = AlphaZeroAgent(
        simulations=args.simulations,
        c_puct=args.c_puct,
        learning_rate=args.lr,
        num_filters=args.num_filters,
        num_residual_blocks=args.num_blocks
    )
    print(f"Done (device: {agent.device})")

    # Resume from checkpoint if specified
    start_iteration = 0
    if args.resume:
        print(f"Resuming from {args.resume}...", end=" ", flush=True)
        agent.load(args.resume)
        # Try to get iteration from checkpoint name
        try:
            start_iteration = int(Path(args.resume).stem.split("_")[-1])
        except:
            pass
        print("Done")

    # Create self-play manager
    opponent_mix = {
        "self": args.self_play_ratio,
        "heuristic": args.heuristic_ratio,
        "random": 1.0 - args.self_play_ratio - args.heuristic_ratio
    }

    manager = SelfPlayManager(
        agent=agent,
        num_workers=args.num_workers,
        games_per_iteration=args.games_per_iter,
        initial_temperature=args.initial_temp,
        final_temperature=args.final_temp,
        temperature_decay_iterations=args.temp_decay_iters,
        opponent_mix=opponent_mix
    )
    manager.iteration = start_iteration

    # Training log
    training_log = []

    print()
    print("Starting training loop...")
    print("=" * 60)

    total_start = time.time()

    for iteration in range(start_iteration, args.iterations):
        iter_start = time.time()
        temperature = manager.get_temperature()

        print(f"\n--- Iteration {iteration + 1}/{args.iterations} ---")
        print(f"Temperature: {temperature:.2f}")

        # Self-play phase
        print(f"Self-play: {args.games_per_iter} games with {args.num_workers} workers...")

        if HAS_TQDM:
            with tqdm(total=args.games_per_iter, desc="Games", leave=False) as pbar:
                stats = manager.run_iteration(
                    progress_callback=lambda c, t: pbar.update(1) if c > pbar.n else None
                )
                pbar.n = args.games_per_iter
                pbar.refresh()
        else:
            stats = manager.run_iteration()

        print(f"  {stats}")
        print(f"  Inference: {agent.get_inference_stats()}")

        # Training phase
        print(f"Training: {args.epochs} epochs, batch size {args.batch_size}...", end=" ", flush=True)
        train_start = time.time()
        losses = agent.train_step(batch_size=args.batch_size, epochs=args.epochs)
        train_time = time.time() - train_start

        if losses:
            mean_loss = np.mean(losses)
            print(f"Done ({train_time:.1f}s, loss={mean_loss:.4f})")
        else:
            mean_loss = float('nan')
            print(f"Skipped (buffer too small: {agent.get_buffer_size()})")

        iter_time = time.time() - iter_start

        # Log entry
        log_entry = {
            "iteration": iteration + 1,
            "temperature": temperature,
            "games": stats.num_games,
            "examples": stats.examples_generated,
            "p0_wins": stats.player0_wins,
            "p1_wins": stats.player1_wins,
            "avg_game_len": stats.avg_game_length,
            "games_per_sec": stats.games_per_second,
            "loss": mean_loss,
            "buffer_size": agent.get_buffer_size(),
            "iter_time": iter_time
        }
        training_log.append(log_entry)

        print(f"  Iteration time: {iter_time:.1f}s | Buffer: {agent.get_buffer_size()}")

        # Save checkpoint
        if (iteration + 1) % args.save_every == 0 or iteration == args.iterations - 1:
            checkpoint_path = save_dir / f"checkpoint_{iteration + 1:04d}.pt"
            agent.save(str(checkpoint_path))
            print(f"  Saved checkpoint: {checkpoint_path}")

            # Also save training log
            log_path = save_dir / "training_log.json"
            with open(log_path, "w") as f:
                json.dump(training_log, f, indent=2)

    # Final summary
    total_time = time.time() - total_start
    print()
    print("=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Total time: {total_time / 60:.1f} minutes")
    print(f"Total games: {manager.total_games}")
    print(f"Total examples: {manager.total_examples}")
    print(f"Final buffer size: {agent.get_buffer_size()}")

    # Save final model
    final_path = save_dir / "santorini_alphazero_final.pt"
    agent.save(str(final_path))
    print(f"Final model saved: {final_path}")

    # Cleanup
    agent.shutdown()
    print("Done!")


if __name__ == "__main__":
    main()
