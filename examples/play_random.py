"""
Example: Play a random game of Santorini.
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from santorini import SantoriniGame
from santorini.utils import play_random_game, test_game


def main():
    print("="*60)
    print("SANTORINI GAME TESTING")
    print("="*60)
    print()

    # Test basic functionality
    print("Testing basic game mechanics...")
    print("-"*60)
    test_game()

    print("\n" + "="*60)
    print("PLAYING RANDOM GAME")
    print("="*60)
    print()

    # Play a random game
    final_game = play_random_game(max_moves=50, verbose=True)

    print()
    print("="*60)
    print("GAME STATISTICS")
    print("="*60)
    print(f"Final state: {final_game}")
    print(f"Game over: {final_game.is_terminal()}")
    if final_game.is_terminal():
        print(f"Winner: Player {final_game.get_winner()}")


if __name__ == "__main__":
    main()
