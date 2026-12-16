import argparse
import json
import random
from datetime import datetime
from pathlib import Path

from dotsandboxes.game import Game
from prompts import build_prompt

PLAYER_NAMES = {0: "Red", 1: "Blue"}


def load_turns(game_dir):
    turns = []
    for path in sorted(game_dir.glob("turn_*.json")):
        with open(path, encoding="utf-8") as f:
            turns.append(json.load(f))
    return turns


def game_from_record(record):
    board = record["board_state"]
    grid = board["grid_size"]
    game = Game(grid_size=grid)
    for i in range(grid + 1):
        for j in range(grid):
            if board["horizontal_lines"][i][j] == 1:
                game.horizontal_lines[i][j] = 0
    for i in range(grid):
        for j in range(grid + 1):
            if board["vertical_lines"][i][j] == 1:
                game.vertical_lines[i][j] = 0
    game.boxes = [row[:] for row in board["box_owners"]]
    game.lines_drawn = sum(
        cell == 1 for row in board["horizontal_lines"] for cell in row
    ) + sum(cell == 1 for row in board["vertical_lines"] for cell in row)
    return game


def player_to_move(record):
    mover = record["current_player"]
    if record["strategy_info"]["completed_boxes_this_turn"]:
        return mover
    return 1 - mover


def build_examples(game_dir, rng):
    examples = []
    turns = load_turns(game_dir)
    for record in turns:
        if record["result"]["game_completed"]:
            continue
        game = game_from_record(record)
        good = game.good_moves()
        if not good:
            continue
        move = list(rng.choice(good))
        player = PLAYER_NAMES[player_to_move(record)]
        prompt = build_prompt(player, record["move_info"]["available_moves"])
        completing = {tuple(m) for m in game.completing_moves()}
        category = "completion" if tuple(move) in completing else "safe"
        examples.append({
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": record["screenshot"]},
                        {"type": "text", "text": prompt},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": f"{move[0]} {move[1]} {move[2]}"},
                    ],
                },
            ],
            "meta": {
                "game_id": record["game_id"],
                "turn": record["turn"],
                "player": player,
                "category": category,
                "target": move,
                "good_moves": [list(m) for m in good],
                "third_edge_moves": [list(m) for m in game.third_edge_moves()],
                "available_moves": [list(m) for m in record["move_info"]["available_moves"]],
            },
        })
    return examples


def split_games(game_dirs, rng, train_ratio=0.8, eval_ratio=0.1):
    dirs = list(game_dirs)
    rng.shuffle(dirs)
    n = len(dirs)
    train_end = int(n * train_ratio)
    eval_end = train_end + int(n * eval_ratio)
    return dirs[:train_end], dirs[train_end:eval_end], dirs[eval_end:]


def build_dataset(raw_dir, seed=42, train_ratio=0.8, eval_ratio=0.1):
    raw_dir = Path(raw_dir)
    rng = random.Random(seed)
    game_dirs = sorted(p for p in raw_dir.iterdir() if p.is_dir() and p.name.startswith("game_"))
    train_dirs, eval_dirs, test_dirs = split_games(game_dirs, rng, train_ratio, eval_ratio)

    splits = {}
    stats = {}
    for name, dirs in (("dataset_train.json", train_dirs),
                       ("dataset_eval.json", eval_dirs),
                       ("dataset_test.json", test_dirs)):
        examples = []
        for game_dir in dirs:
            examples.extend(build_examples(game_dir, rng))
        splits[name] = examples
        stats[name] = {
            "games": len(dirs),
            "examples": len(examples),
            "completions": sum(1 for e in examples if e["meta"]["category"] == "completion"),
            "safe": sum(1 for e in examples if e["meta"]["category"] == "safe"),
        }
    return splits, stats


def main():
    parser = argparse.ArgumentParser(description="Build the training dataset from recorded games")
    parser.add_argument("--raw", default="data/raw", help="directory with recorded games")
    parser.add_argument("--out", default="data/prepared", help="output directory")
    parser.add_argument("--seed", type=int, default=42, help="seed for split and target sampling")
    args = parser.parse_args()

    splits, stats = build_dataset(args.raw, seed=args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, examples in splits.items():
        with open(out_dir / name, "w", encoding="utf-8") as f:
            json.dump(examples, f, indent=2)

    total = sum(s["examples"] for s in stats.values())
    info = {
        "dataset_seed": args.seed,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "total_games": sum(s["games"] for s in stats.values()),
        "total_examples": total,
        "splits": stats,
    }
    info_path = out_dir / "dataset_info.json"
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print(f"Dataset built from {info['total_games']} games, {total} examples")
    for name, s in stats.items():
        print(f"  {name}: {s['examples']} examples from {s['games']} games "
              f"({s['completions']} completions, {s['safe']} safe)")
    print(f"Dataset info (seed {args.seed}) saved to {info_path}")


if __name__ == "__main__":
    main()
