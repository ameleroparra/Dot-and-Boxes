import json
import os

import pytest

from prepare_dataset import build_dataset


def write_game(raw_dir, game_id, turns):
    game_dir = os.path.join(str(raw_dir), f"game_{game_id}")
    os.makedirs(game_dir, exist_ok=True)
    for turn in turns:
        with open(os.path.join(game_dir, f"turn_{turn['turn']:03d}.json"), "w", encoding="utf-8") as f:
            json.dump(turn, f)


def make_turn(game_id, turn, lines_h, lines_v, boxes, current_player, completed, screenshot):
    return {
        "game_id": game_id,
        "turn": turn,
        "screenshot": screenshot,
        "current_player": current_player,
        "board_state": {
            "grid_size": 4,
            "horizontal_lines": lines_h,
            "vertical_lines": lines_v,
            "box_owners": boxes,
        },
        "move_info": {"available_moves": [], "total_possible_moves": 40,
                      "moves_made": 0, "remaining_moves": 40},
        "strategy_info": {"completed_boxes_this_turn": completed},
        "result": {"game_completed": False, "final_scores": None, "winner": None},
    }


def empty_lines():
    return [[0] * 4 for _ in range(5)], [[0] * 5 for _ in range(4)]


@pytest.fixture()
def raw_dir(tmp_path):
    lines_h, lines_v = empty_lines()
    boxes = [[None] * 4 for _ in range(4)]
    lines_h[0][0] = 1
    lines_h[1][0] = 1
    lines_v[0][0] = 1
    turns = [
        make_turn(1, 1, lines_h, lines_v, boxes, 0, False, "data/raw/game_1/turn_001.png"),
        make_turn(1, 2, lines_h, lines_v, boxes, 1, False, "data/raw/game_1/turn_002.png"),
    ]
    write_game(tmp_path, 1, turns)

    lines_h2, lines_v2 = empty_lines()
    boxes2 = [[None] * 4 for _ in range(4)]
    lines_h2[2][2] = 1
    turns2 = [
        make_turn(2, 1, lines_h2, lines_v2, boxes2, 0, False, "data/raw/game_2/turn_001.png"),
        make_turn(2, 2, lines_h2, lines_v2, boxes2, 1, True, "data/raw/game_2/turn_002.png"),
    ]
    write_game(tmp_path, 2, turns2)
    return tmp_path


def test_build_dataset_produces_examples_with_good_targets(raw_dir):
    splits, _ = build_dataset(str(raw_dir), seed=1)
    all_examples = splits["dataset_train.json"] + splits["dataset_eval.json"] + splits["dataset_test.json"]

    assert len(all_examples) == 4
    for ex in all_examples:
        target = tuple(ex["meta"]["target"])
        assert target in {tuple(m) for m in ex["meta"]["good_moves"]}
        assert ex["messages"][1]["content"][0]["text"] == f"{target[0]} {target[1]} {target[2]}"

    completion_examples = [e for e in all_examples if e["meta"]["game_id"] == 1]
    assert len(completion_examples) == 2
    for ex in completion_examples:
        assert ex["meta"]["category"] == "completion"
        assert ex["meta"]["good_moves"] == [["v", 0, 1]]
        assert ex["meta"]["target"] == ["v", 0, 1]

    safe_examples = [e for e in all_examples if e["meta"]["game_id"] == 2]
    assert len(safe_examples) == 2
    for ex in safe_examples:
        assert ex["meta"]["category"] == "safe"
        assert tuple(ex["meta"]["target"]) in {tuple(m) for m in ex["meta"]["good_moves"]}


def test_build_dataset_splits_by_game(raw_dir):
    splits, _ = build_dataset(str(raw_dir), seed=1)
    train_games = {e["meta"]["game_id"] for e in splits["dataset_train.json"]}
    eval_games = {e["meta"]["game_id"] for e in splits["dataset_eval.json"]}
    test_games = {e["meta"]["game_id"] for e in splits["dataset_test.json"]}
    assert not (train_games & eval_games)
    assert not (train_games & test_games)
    assert not (eval_games & test_games)
    assert len(train_games) + len(eval_games) + len(test_games) == 2


def test_build_dataset_prompt_uses_shared_builder(raw_dir):
    splits, _ = build_dataset(str(raw_dir), seed=1)
    example = splits["dataset_train.json"][0]
    prompt = example["messages"][0]["content"][1]["text"]
    assert "available moves are:" in prompt
    assert "h ROW COL or v ROW COL" in prompt


def test_build_dataset_skips_finished_games(raw_dir):
    boxes = [[0] * 4 for _ in range(4)]
    lines_full_h = [[1] * 4 for _ in range(5)]
    lines_full_v = [[1] * 5 for _ in range(4)]
    final = make_turn(3, 1, lines_full_h, lines_full_v, boxes, 0, True, "data/raw/game_3/turn_001.png")
    final["result"]["game_completed"] = True
    write_game(raw_dir, 3, [final])

    splits, _ = build_dataset(str(raw_dir), seed=1)
    all_games = {e["meta"]["game_id"]
                 for split in splits.values() for e in split}
    assert 3 not in all_games
