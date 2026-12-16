import argparse
import json
import os
import random
import subprocess
import time
from datetime import datetime

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from .game import Game
from .main import play_move
from .recorder import GameRecorder
from .render import Renderer


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def append_simulation_manifest(out_dir, record):
    manifest_path = os.path.join(out_dir, "simulations.jsonl")
    with open(manifest_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return manifest_path


def simulate_games(num_games, out_dir, seed=None):
    rng = random.Random(seed)
    renderer = Renderer()
    total_turns = 0
    first_game_id = None
    last_game_id = None
    start = time.perf_counter()

    for n in range(num_games):
        game = Game(rng=rng)
        recorder = GameRecorder(out_dir)
        if first_game_id is None:
            first_game_id = recorder.game_id
        last_game_id = recorder.game_id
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

    manifest_path = append_simulation_manifest(out_dir, {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "num_games": num_games,
        "first_game_id": first_game_id,
        "last_game_id": last_game_id,
        "total_turns": total_turns,
        "git_commit": git_commit(),
    })
    print(f"Batch manifest appended to {manifest_path}")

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
