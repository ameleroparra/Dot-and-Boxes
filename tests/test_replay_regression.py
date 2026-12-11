import json
from pathlib import Path

import pytest


def apply(game, move):
    game.apply_move(move[0], move[1], move[2], game.current_player)

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"


def load_turns(game_dir):
    return [json.load(open(f, encoding="utf-8")) for f in sorted(game_dir.glob("turn_*.json"))]


def reset_board(game):
    game.horizontal_lines = [
        [None] * game.GRID_SIZE for _ in range(game.GRID_SIZE + 1)
    ]
    game.vertical_lines = [
        [None] * (game.GRID_SIZE + 1) for _ in range(game.GRID_SIZE)
    ]
    game.boxes = [[None] * game.GRID_SIZE for _ in range(game.GRID_SIZE)]
    game.scores = [0, 0]
    game.current_player = 0
    game.lines_drawn = 0


def compare_state(game, recorded, check_player=True):
    expected_h = [[1 if c is not None else 0 for c in row] for row in game.horizontal_lines]
    expected_v = [[1 if c is not None else 0 for c in row] for row in game.vertical_lines]
    assert expected_h == recorded["board_state"]["horizontal_lines"]
    assert expected_v == recorded["board_state"]["vertical_lines"]
    assert game.boxes == recorded["board_state"]["box_owners"]
    assert game.scores == [recorded["scores"]["red"], recorded["scores"]["blue"]]
    if check_player:
        assert game.current_player == recorded["current_player"]
    assert game.lines_drawn == recorded["move_info"]["moves_made"]


def list_game_dirs():
    if not DATA_DIR.exists():
        return []
    return sorted(p for p in DATA_DIR.iterdir() if p.is_dir() and p.name.startswith("game_"))


@pytest.mark.parametrize("game_dir", list_game_dirs(), ids=lambda p: p.name)
def test_replay_recorded_game_matches_recorded_state(game, game_dir):
    turns = load_turns(game_dir)
    assert turns, f"no turns recorded in {game_dir}"

    reset_board(game)
    compare_state(game, turns[0])
    prev_scores = [turns[0]["scores"]["red"], turns[0]["scores"]["blue"]]

    for recorded in turns[1:]:
        move = recorded["move_taken"]
        if move is not None:
            move = tuple(move)
            assert game.is_valid_move(move), (
                f"{game_dir.name}: recorded move {move} at turn {recorded['turn']} is not valid"
            )
            apply(game, move)
            completed = game.check_completed_boxes()
            scores_changed = [recorded["scores"]["red"], recorded["scores"]["blue"]] != prev_scores
            assert completed == scores_changed
            if recorded["strategy_info"]["completed_boxes_this_turn"]:
                assert completed, (
                    f"{game_dir.name}: recorded completion flag is True at turn {recorded['turn']} "
                    "but no box was completed"
                )
            compare_state(game, recorded)
            if not completed:
                game.current_player = 1 - game.current_player
        else:
            compare_state(game, recorded, check_player=False)
        prev_scores = [recorded["scores"]["red"], recorded["scores"]["blue"]]


def test_old_recording_bug_completion_flag_not_set(game):
    """
    Characterizes a bug in the pre-refactor recorder: from game_31 onwards,
    save_game_state_json was called without completed_this_turn, so the flag
    stays False even when a box was completed (visible in the score delta).
    """
    game_dir = DATA_DIR / "game_31"
    if not game_dir.exists():
        pytest.skip("game_31 not present in data/raw")

    turns = load_turns(game_dir)
    flagged = sum(
        1 for t in turns if t["strategy_info"]["completed_boxes_this_turn"]
    )
    scored = 0
    prev = [turns[0]["scores"]["red"], turns[0]["scores"]["blue"]]
    for t in turns[1:]:
        cur = [t["scores"]["red"], t["scores"]["blue"]]
        if cur != prev:
            scored += 1
        prev = cur

    assert flagged == 0
    assert scored > 0
