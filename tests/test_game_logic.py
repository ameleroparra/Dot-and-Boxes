import random

from dotsandboxes.game import Game


def test_available_moves_initial_count(game):
    assert len(game.available_moves()) == 40
    assert game.total_lines == 40


def test_available_moves_shrink_after_move(game):
    game.apply_move(("h", 0, 0))
    moves = game.available_moves()
    assert len(moves) == 39
    assert ("h", 0, 0) not in moves


def test_is_valid_move_accepts_free_lines(game):
    assert game.is_valid_move(("h", 0, 0))
    assert game.is_valid_move(("h", 4, 3))
    assert game.is_valid_move(("v", 0, 0))
    assert game.is_valid_move(("v", 3, 4))


def test_is_valid_move_rejects_out_of_range(game):
    assert not game.is_valid_move(("h", 5, 0))
    assert not game.is_valid_move(("h", -1, 0))
    assert not game.is_valid_move(("h", 0, 4))
    assert not game.is_valid_move(("v", 4, 0))
    assert not game.is_valid_move(("v", 0, 5))


def test_is_valid_move_rejects_bad_input(game):
    assert not game.is_valid_move(None)
    assert not game.is_valid_move(("x", 0, 0))
    assert not game.is_valid_move(("h",))
    assert not game.is_valid_move("h 0 0")


def test_is_valid_move_rejects_occupied_line(game):
    game.apply_move(("h", 0, 0))
    assert not game.is_valid_move(("h", 0, 0))
    assert game.is_valid_move(("h", 0, 1))


def test_apply_move_updates_lines_and_counter(game):
    game.apply_move(("h", 0, 0))
    game.apply_move(("v", 0, 0))
    assert game.horizontal_lines[0][0] == 0
    assert game.vertical_lines[0][0] == 0
    assert game.lines_drawn == 2


def test_undo_move_restores_state(game):
    game.apply_move(("h", 0, 0))
    game.undo_move(("h", 0, 0))
    assert game.horizontal_lines[0][0] is None
    assert game.lines_drawn == 0
    assert game.available_moves()[0] == ("h", 0, 0)


def test_check_completed_boxes_assigns_owner_and_score(game):
    for move in [("h", 0, 0), ("h", 1, 0), ("v", 0, 0)]:
        game.apply_move(move)
    assert not game.check_completed_boxes()
    game.apply_move(("v", 0, 1))
    assert game.check_completed_boxes()
    assert game.boxes[0][0] == 0
    assert game.scores[0] == 1


def test_single_move_can_complete_two_boxes(game):
    for move in [("h", 0, 0), ("h", 1, 0), ("v", 0, 0), ("h", 0, 1),
                 ("h", 1, 1), ("v", 0, 2)]:
        game.apply_move(move)
    assert not game.check_completed_boxes()
    game.apply_move(("v", 0, 1))
    assert game.check_completed_boxes()
    assert game.boxes[0][0] == 0
    assert game.boxes[0][1] == 0
    assert game.scores[0] == 2


def test_check_completed_boxes_ignores_owned_boxes(game):
    for move in [("h", 0, 0), ("h", 1, 0), ("v", 0, 0), ("v", 0, 1)]:
        game.apply_move(move)
    game.check_completed_boxes()
    assert game.check_completed_boxes() is False
    assert game.scores[0] == 1


def test_count_box_edges(game):
    for move in [("h", 0, 0), ("h", 1, 0), ("v", 0, 0), ("h", 0, 1)]:
        game.apply_move(move)
    assert game.count_box_edges(0, 0) == 3
    assert game.count_box_edges(0, 1) == 1


def test_will_create_third_edge_detects_dangerous_move(game):
    for move in [("h", 0, 0), ("h", 1, 0)]:
        game.apply_move(move)
    assert game.will_create_third_edge(("v", 0, 0))
    assert game.will_create_third_edge(("v", 0, 1))


def test_will_create_third_edge_safe_moves(game):
    game.apply_move(("h", 0, 0))
    assert not game.will_create_third_edge(("h", 0, 1))
    assert not game.will_create_third_edge(("v", 0, 0))


def test_will_create_third_edge_ignores_owned_boxes(game):
    for move in [("h", 0, 0), ("h", 1, 0), ("v", 0, 0), ("v", 0, 1)]:
        game.apply_move(move)
    game.check_completed_boxes()
    assert not game.will_create_third_edge(("h", 0, 0))


def test_bot_completes_box_when_possible(game):
    for move in [("h", 0, 0), ("h", 1, 0), ("v", 0, 0)]:
        game.apply_move(move)
    assert game.bot_move() == ("v", 0, 1)


def test_bot_avoids_creating_third_edge():
    game = Game(rng=random.Random(0))
    for move in [("h", 0, 0), ("h", 1, 0)]:
        game.apply_move(move)
    for _ in range(20):
        move = game.bot_move()
        assert not game.will_create_third_edge(move)


def test_bot_returns_none_when_board_full(game):
    for i in range(game.grid_size + 1):
        for j in range(game.grid_size):
            game.apply_move(("h", i, j))
    for i in range(game.grid_size):
        for j in range(game.grid_size + 1):
            game.apply_move(("v", i, j))
    assert game.bot_move() is None


def test_count_potential_boxes(game):
    for move in [("h", 0, 0), ("h", 1, 0)]:
        game.apply_move(move)
    result = game.count_potential_boxes()
    assert result == {"boxes_with_2_edges": 1, "boxes_with_3_edges": 0}
    game.apply_move(("v", 0, 0))
    result = game.count_potential_boxes()
    assert result == {"boxes_with_2_edges": 0, "boxes_with_3_edges": 1}


def test_get_line_clicked_maps_horizontal_line(game, renderer):
    assert renderer.get_line_clicked(game, (150, 100)) == ("h", 0, 0)
    assert renderer.get_line_clicked(game, (150, 200)) == ("h", 1, 0)


def test_get_line_clicked_maps_vertical_line(game, renderer):
    assert renderer.get_line_clicked(game, (100, 150)) == ("v", 0, 0)
    assert renderer.get_line_clicked(game, (200, 150)) == ("v", 0, 1)


def test_get_line_clicked_ignores_occupied_line(game, renderer):
    game.apply_move(("h", 0, 0))
    assert renderer.get_line_clicked(game, (150, 100)) is None


def test_get_line_clicked_returns_none_outside_board(game, renderer):
    assert renderer.get_line_clicked(game, (10, 10)) is None
    assert renderer.get_line_clicked(game, (590, 590)) is None


def test_full_game_invariants():
    game = Game(rng=random.Random(42))
    while not game.is_finished:
        move = game.bot_move()
        game.apply_move(move)
        completed = game.check_completed_boxes()
        if not completed:
            game.current_player = 1 - game.current_player
    assert game.is_finished
    assert sum(game.scores) == game.grid_size * game.grid_size
    assert all(cell is not None for row in game.boxes for cell in row)
    assert all(
        game.horizontal_lines[i][j] is not None
        for i in range(game.grid_size + 1)
        for j in range(game.grid_size)
    )
    assert all(
        game.vertical_lines[i][j] is not None
        for i in range(game.grid_size)
        for j in range(game.grid_size + 1)
    )
