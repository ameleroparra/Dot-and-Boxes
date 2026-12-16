import glob
import json
import os

from dotsandboxes.game import Game
from dotsandboxes.simulate import simulate_games


def test_simulate_creates_valid_games(tmp_path):
    simulate_games(num_games=2, out_dir=str(tmp_path), seed=1)

    game_dirs = sorted(glob.glob(os.path.join(str(tmp_path), "game_*")))
    assert len(game_dirs) == 2

    for game_dir in game_dirs:
        pngs = sorted(glob.glob(os.path.join(game_dir, "turn_*.png")))
        jsons = sorted(glob.glob(os.path.join(game_dir, "turn_*.json")))
        assert len(pngs) == len(jsons) >= 2
        with open(pngs[0], "rb") as f:
            assert f.read(4) == b"\x89PNG"
        with open(jsons[0], encoding="utf-8") as f:
            state = json.load(f)
        assert state["board_state"]["grid_size"] == 4
        assert state["move_info"]["total_possible_moves"] == 40
        with open(jsons[-1], encoding="utf-8") as f:
            last = json.load(f)
        assert last["result"]["game_completed"] is True


def test_simulate_writes_batch_manifest(tmp_path):
    simulate_games(num_games=2, out_dir=str(tmp_path), seed=7)

    manifest_path = os.path.join(str(tmp_path), "simulations.jsonl")
    assert os.path.exists(manifest_path)
    with open(manifest_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    assert len(records) == 1
    record = records[0]
    assert record["seed"] == 7
    assert record["num_games"] == 2
    assert record["first_game_id"] == 1
    assert record["last_game_id"] == 2
    assert record["total_turns"] > 0
    assert "timestamp" in record
    assert "git_commit" in record


def test_simulate_manifest_accumulates_batches(tmp_path):
    simulate_games(num_games=1, out_dir=str(tmp_path), seed=1)
    simulate_games(num_games=1, out_dir=str(tmp_path), seed=2)

    with open(os.path.join(str(tmp_path), "simulations.jsonl"), encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    assert len(records) == 2
    assert records[0]["seed"] == 1
    assert records[1]["seed"] == 2
    assert records[1]["first_game_id"] == records[0]["last_game_id"] + 1


def test_simulate_replays_correctly(tmp_path):
    simulate_games(num_games=2, out_dir=str(tmp_path), seed=2)

    for game_dir in sorted(glob.glob(os.path.join(str(tmp_path), "game_*"))):
        turns = []
        for f in sorted(glob.glob(os.path.join(game_dir, "turn_*.json"))):
            with open(f, encoding="utf-8") as fh:
                turns.append(json.load(fh))
        game = Game()
        prev_scores = [turns[0]["scores"]["red"], turns[0]["scores"]["blue"]]

        for recorded in turns[1:]:
            move = recorded["move_taken"]
            if move is not None:
                game.apply_move(tuple(move))
                completed = game.check_completed_boxes()
                scores_changed = [recorded["scores"]["red"], recorded["scores"]["blue"]] != prev_scores
                assert completed == scores_changed
                if not completed:
                    game.current_player = 1 - game.current_player
            prev_scores = [recorded["scores"]["red"], recorded["scores"]["blue"]]

        assert game.is_finished


def test_same_seed_produces_same_moves(tmp_path):
    def collect_moves(out_dir):
        simulate_games(num_games=2, out_dir=str(out_dir), seed=42)
        moves = []
        for f in sorted(glob.glob(os.path.join(str(out_dir), "game_*", "turn_*.json"))):
            with open(f, encoding="utf-8") as fh:
                move = json.load(fh)["move_taken"]
            if move is not None:
                moves.append(tuple(move))
        return moves

    assert collect_moves(tmp_path / "run1") == collect_moves(tmp_path / "run2")


def test_different_seed_produces_different_moves(tmp_path):
    def collect_moves(out_dir, seed):
        simulate_games(num_games=2, out_dir=str(out_dir), seed=seed)
        moves = []
        for f in sorted(glob.glob(os.path.join(str(out_dir), "game_*", "turn_*.json"))):
            with open(f, encoding="utf-8") as fh:
                move = json.load(fh)["move_taken"]
            if move is not None:
                moves.append(tuple(move))
        return moves

    assert collect_moves(tmp_path / "run1", 1) != collect_moves(tmp_path / "run2", 2)
