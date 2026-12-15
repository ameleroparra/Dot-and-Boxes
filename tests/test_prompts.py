from prompts import build_prompt, parse_move


def test_parse_move_reads_plain_format():
    assert parse_move("h 4 3") == ("h", 4, 3)
    assert parse_move("v 0 2") == ("v", 0, 2)


def test_parse_move_extracts_move_from_longer_text():
    assert parse_move("The move is h 2 1.") == ("h", 2, 1)
    assert parse_move("My choice: v 3 4") == ("v", 3, 4)


def test_parse_move_rejects_list_repr_format():
    assert parse_move("['h', 4, 3]") is None


def test_parse_move_rejects_garbage():
    assert parse_move("") is None
    assert parse_move("no move here") is None
    assert parse_move("x 1 2") is None
    assert parse_move(None) is None


def test_build_prompt_contains_player_and_moves():
    prompt = build_prompt("Blue", [("h", 0, 0), ("v", 1, 2)])
    assert "Blue" in prompt
    assert "h 0 0" in prompt
    assert "v 1 2" in prompt
    assert "h ROW COL" in prompt


def test_build_prompt_lists_every_move():
    moves = [("h", 0, 0), ("h", 4, 3), ("v", 3, 4)]
    prompt = build_prompt("Red", moves)
    for m in moves:
        assert f"{m[0]} {m[1]} {m[2]}" in prompt
