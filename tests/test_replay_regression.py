import json
from pathlib import Path

import pytest

from dotsandboxes.game import Game

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"


def load_turns(game_dir):
    return [json.load(open(f, encoding="utf-8")) for f in sorted(game_dir.glob("turn_*.json"))]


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
    dirs = sorted(p for p in DATA_DIR.iterdir() if p.is_dir() and p.name.startswith("game_"))
    return dirs[:10]


@pytest.mark.parametrize("game_dir", list_game_dirs(), ids=lambda p: p.name)
def test_replay_recorded_game_matches_recorded_state(game_dir):
    turns = load_turns(game_dir)
    assert turns, f"no turns recorded in {game_dir}"

    game = Game()
    compare_state(game, turns[0])
    prev_scores = [turns[0]["scores"]["red"], turns[0]["scores"]["blue"]]

    for recorded in turns[1:]:
        move = recorded["move_taken"]
        if move is not None:
            move = tuple(move)
            assert game.is_valid_move(move), (
                f"{game_dir.name}: recorded move {move} at turn {recorded['turn']} is not valid"
            )
            game.apply_move(move)
            completed = game.check_completed_boxes()
            scores_changed = [recorded["scores"]["red"], recorded["scores"]["blue"]] != prev_scores
            assert completed == scores_changed
            assert completed == recorded["strategy_info"]["completed_boxes_this_turn"], (
                f"{game_dir.name}: completion mismatch at turn {recorded['turn']}"
            )
            compare_state(game, recorded)
            if not completed:
                game.current_player = 1 - game.current_player
        else:
            compare_state(game, recorded, check_player=False)
        prev_scores = [recorded["scores"]["red"], recorded["scores"]["blue"]]
