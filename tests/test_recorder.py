import json
import os

from dotsandboxes.recorder import GameRecorder


def make_recorder(tmp_path, existing_ids=()):
    for i in existing_ids:
        os.makedirs(os.path.join(str(tmp_path), f"game_{i}"), exist_ok=True)
    return GameRecorder(str(tmp_path))


def test_save_turn_screenshot_creates_files(game, screen, tmp_path):
    recorder = make_recorder(tmp_path)
    path = recorder.save_turn(screen, game)
    assert os.path.exists(path)
    assert path == os.path.join(str(tmp_path), "game_1", "turn_001.png")
    assert recorder.turn == 1
    assert recorder.last_screenshot == path


def test_save_game_state_json_schema(game, screen, tmp_path):
    recorder = make_recorder(tmp_path)

    game.apply_move(("h", 0, 0))
    recorder.save_turn(screen, game, last_move=("h", 0, 0), completed_this_turn=False)
    state_path = os.path.join(str(tmp_path), "game_1", "turn_001.json")

    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)

    assert state["game_id"] == 1
    assert state["turn"] == 1
    assert state["screenshot"] == "data/raw/game_1/turn_001.png"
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
    assert state["strategy_info"]["potential_boxes"] == {"boxes_with_2_edges": 0, "boxes_with_3_edges": 0}
    assert state["strategy_info"]["game_phase"] == "early"
    assert state["strategy_info"]["score_difference"] == 0
    assert state["strategy_info"]["is_winning"] is False
    assert state["result"] == {"game_completed": False, "final_scores": None, "winner": None}


def test_save_game_state_json_final_result(game, screen, tmp_path):
    recorder = make_recorder(tmp_path)

    game.scores = [5, 3]
    game.lines_drawn = game.total_lines
    recorder.save_turn(screen, game)
    state_path = os.path.join(str(tmp_path), "game_1", "turn_001.json")

    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)

    assert state["result"]["game_completed"] is True
    assert state["result"]["final_scores"] == {"red": 5, "blue": 3}
    assert state["result"]["winner"] == 0


def test_save_game_state_json_tie(game, screen, tmp_path):
    recorder = make_recorder(tmp_path)

    game.scores = [4, 4]
    game.lines_drawn = game.total_lines
    recorder.save_turn(screen, game)
    state_path = os.path.join(str(tmp_path), "game_1", "turn_001.json")

    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)

    assert state["result"]["winner"] == "tie"


def test_turn_numbering_increments(game, screen, tmp_path):
    recorder = make_recorder(tmp_path)
    recorder.save_turn(screen, game)
    recorder.save_turn(screen, game)
    assert os.path.exists(os.path.join(str(tmp_path), "game_1", "turn_002.png"))
    assert os.path.exists(os.path.join(str(tmp_path), "game_1", "turn_002.json"))
    assert recorder.turn == 2


def test_game_id_increments_past_existing(game, tmp_path):
    recorder = make_recorder(tmp_path, existing_ids=(5, 12))
    assert recorder.game_id == 13


def test_game_id_starts_at_one_for_empty_dir(tmp_path):
    recorder = GameRecorder(str(tmp_path))
    assert recorder.game_id == 1


def test_game_id_starts_at_one_for_missing_dir(tmp_path):
    recorder = GameRecorder(os.path.join(str(tmp_path), "does_not_exist"))
    assert recorder.game_id == 1


def test_screenshot_is_valid_png(game, screen, tmp_path):
    recorder = make_recorder(tmp_path)
    path = recorder.save_turn(screen, game)
    with open(path, "rb") as f:
        header = f.read(8)
    assert header[:4] == b"\x89PNG"
