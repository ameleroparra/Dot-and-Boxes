
from dotsandboxes.game import Game


def test_completing_moves_finds_the_fourth_edge():
    game = Game()
    for move in [("h", 0, 0), ("h", 1, 0), ("v", 0, 0)]:
        game.apply_move(move)
    assert game.completing_moves() == [("v", 0, 1)]


def test_completing_moves_empty_when_no_box_ready():
    game = Game()
    game.apply_move(("h", 0, 0))
    assert game.completing_moves() == []


def test_third_edge_moves_detects_dangerous_options():
    game = Game()
    for move in [("h", 0, 0), ("h", 1, 0)]:
        game.apply_move(move)
    dangerous = game.third_edge_moves()
    assert ("v", 0, 0) in dangerous
    assert ("v", 0, 1) in dangerous
    assert ("h", 0, 1) not in dangerous


def test_safe_moves_excludes_third_edge_moves():
    game = Game()
    for move in [("h", 0, 0), ("h", 1, 0)]:
        game.apply_move(move)
    safe = game.safe_moves()
    assert ("h", 0, 1) in safe
    assert ("v", 0, 0) not in safe
    assert ("v", 0, 1) not in safe


def test_good_moves_prefers_completions_over_safety():
    game = Game()
    for move in [("h", 0, 0), ("h", 1, 0), ("v", 0, 0)]:
        game.apply_move(move)
    good = game.good_moves()
    assert good == [("v", 0, 1)]
    assert ("v", 0, 1) not in game.third_edge_moves()


def test_good_moves_falls_back_to_safe_moves():
    game = Game()
    game.apply_move(("h", 0, 0))
    good = game.good_moves()
    assert ("h", 0, 1) in good
    assert all(move not in game.third_edge_moves() for move in good)


def test_good_moves_empty_when_every_move_creates_third_edge():
    game = Game(grid_size=2)
    for move in [("h", 1, 0), ("h", 1, 1), ("v", 0, 1), ("v", 1, 1)]:
        game.apply_move(move)
    assert len(game.available_moves()) == 8
    assert game.good_moves() == []
    assert set(game.third_edge_moves()) == set(game.available_moves())


def test_bot_move_returns_good_move():
    game = Game(rng=__import__("random").Random(0))
    for move in [("h", 0, 0), ("h", 1, 0), ("v", 0, 0)]:
        game.apply_move(move)
    assert game.bot_move() == ("v", 0, 1)
