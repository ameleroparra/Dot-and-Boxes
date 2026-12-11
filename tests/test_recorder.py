import json
import os

import pygame


def test_save_turn_screenshot_creates_files(game, tmp_path, monkeypatch):
    monkeypatch.setattr(game, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(game, "game_id", 7)
    monkeypatch.setattr(game, "turn", 0)

    path = game.save_turn_screenshot()
    assert os.path.exists(path)
    assert path == os.path.join(str(tmp_path), "game_7", "turn_001.png")
    assert game.turn == 1


def test_save_game_state_json_schema(game, tmp_path, monkeypatch):
    monkeypatch.setattr(game, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(game, "game_id", 7)
    monkeypatch.setattr(game, "turn", 0)

    game.apply_move("h", 0, 0, game.current_player)
    game.save_turn_screenshot()
    state_path = game.save_game_state_json(last_move=("h", 0, 0), completed_this_turn=False)

    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)

    assert state["game_id"] == 7
    assert state["turn"] == 1
    assert state["screenshot"] == "data/raw/game_7/turn_001.png"
    assert state["current_player"] == 0
    assert state["player_names"] == {"0": "red", "1": "blue"}
    assert state["scores"] == {"red": 0, "blue": 0}
    assert state["board_state"]["grid_size"] == 4
    assert state["board_state"]["horizontal_lines"][0][0] == 1
    assert state["board_state"]["vertical_lines"][0][0] == 0
    assert state["board_state"]["box_owners"][0][0] is None
    available = state["move_info"]["available_moves"]
    assert len(available) == 39
    assert available[0] == ["h", 0, 1]
    assert ["h", 0, 0] not in available
    assert state["move_info"]["total_possible_moves"] == 40
    assert state["move_info"]["moves_made"] == 1
    assert state["move_info"]["remaining_moves"] == 39
    assert state["move_taken"] == ["h", 0, 0]
    assert state["strategy_info"]["completed_boxes_this_turn"] is False
    assert state["strategy_info"]["potential_boxes"] == {"boxes_with_3_edges": 0, "total_potential_boxes": 0}
    assert state["strategy_info"]["game_phase"] == "early"
    assert state["strategy_info"]["score_difference"] == 0
    assert state["strategy_info"]["is_winning"] is False
    assert state["result"] == {"game_completed": False, "final_scores": None, "winner": None}


def test_save_game_state_json_final_result(game, tmp_path, monkeypatch):
    monkeypatch.setattr(game, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(game, "game_id", 7)
    monkeypatch.setattr(game, "turn", 0)

    game.scores = [5, 3]
    game.lines_drawn = game.total_lines
    game.save_turn_screenshot()
    state_path = game.save_game_state_json(last_move=None)

    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)

    assert state["result"]["game_completed"] is True
    assert state["result"]["final_scores"] == {"red": 5, "blue": 3}
    assert state["result"]["winner"] == 0


def test_save_game_state_json_tie(game, tmp_path, monkeypatch):
    monkeypatch.setattr(game, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(game, "game_id", 7)
    monkeypatch.setattr(game, "turn", 0)

    game.scores = [4, 4]
    game.lines_drawn = game.total_lines
    game.save_turn_screenshot()
    state_path = game.save_game_state_json(last_move=None)

    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)

    assert state["result"]["winner"] == "tie"


def test_get_next_game_id_increments(game, tmp_path, monkeypatch):
    monkeypatch.setattr(game, "DATA_DIR", str(tmp_path))
    os.makedirs(os.path.join(str(tmp_path), "game_5"))
    os.makedirs(os.path.join(str(tmp_path), "game_12"))
    assert game.get_next_game_id() == 13


def test_get_next_game_id_empty_dir(game, tmp_path, monkeypatch):
    monkeypatch.setattr(game, "DATA_DIR", str(tmp_path))
    assert game.get_next_game_id() == 1


def test_get_next_game_id_missing_dir(game, tmp_path, monkeypatch):
    monkeypatch.setattr(game, "DATA_DIR", os.path.join(str(tmp_path), "does_not_exist"))
    assert game.get_next_game_id() == 1


def test_screenshot_is_valid_png(game, tmp_path, monkeypatch):
    monkeypatch.setattr(game, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(game, "game_id", 7)
    monkeypatch.setattr(game, "turn", 0)

    path = game.save_turn_screenshot()
    with open(path, "rb") as f:
        header = f.read(8)
    assert header[:4] == b"\x89PNG"
