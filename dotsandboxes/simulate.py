import argparse
import os
import random
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from .game import Game
from .main import play_move
from .recorder import GameRecorder
from .render import Renderer


def simulate_games(num_games, out_dir, seed=None):
    rng = random.Random(seed)
    renderer = Renderer()
    total_turns = 0
    start = time.perf_counter()

    for n in range(num_games):
        game = Game(rng=rng)
        recorder = GameRecorder(out_dir)
        recorder.save_turn(renderer.screen, game)
        while not game.is_finished:
            play_move(game, game.bot_move(), renderer, recorder)
        recorder.save_turn(renderer.screen, game)
        total_turns += recorder.turn

        if (n + 1) % 10 == 0 or n + 1 == num_games:
            elapsed = time.perf_counter() - start
            print(f"Simulated {n + 1}/{num_games} games, {total_turns} turns, {elapsed:.1f}s elapsed")

    elapsed = time.perf_counter() - start
    print(f"Done: {num_games} games, {total_turns} turns, {elapsed:.1f}s total "
          f"({num_games / elapsed:.1f} games/sec)" if elapsed > 0 else f"Done: {num_games} games")
    pygame.quit()
    return total_turns


def main():
    parser = argparse.ArgumentParser(description="Simulate headless bot-vs-bot games")
    parser.add_argument("--games", type=int, default=100, help="number of games to simulate")
    parser.add_argument("--seed", type=int, default=None, help="RNG seed for reproducible randomness")
    parser.add_argument("--out", default=os.path.join("data", "raw"), help="output directory")
    args = parser.parse_args()
    simulate_games(args.games, args.out, seed=args.seed)


if __name__ == "__main__":
    main()
