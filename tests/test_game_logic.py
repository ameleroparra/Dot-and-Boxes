import random

import pytest


def apply(game, move):
    game.apply_move(move[0], move[1], move[2], game.current_player)


def test_available_moves_initial_count(game):
    assert len(game.get_available_moves()) == 40
    assert game.total_lines == 40


def test_available_moves_shrink_after_move(game):
    apply(game, ("h", 0, 0))
    moves = game.get_available_moves()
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
    apply(game, ("h", 0, 0))
    assert not game.is_valid_move(("h", 0, 0))
    assert game.is_valid_move(("h", 0, 1))


def test_apply_move_updates_lines_and_counter(game):
    apply(game, ("h", 0, 0))
    apply(game, ("v", 0, 0))
    assert game.horizontal_lines[0][0] == 0
    assert game.vertical_lines[0][0] == 0
    assert game.lines_drawn == 2


def test_check_completed_boxes_assigns_owner_and_score(game):
    for move in [("h", 0, 0), ("h", 1, 0), ("v", 0, 0)]:
        apply(game, move)
    assert not game.check_completed_boxes()
    apply(game, ("v", 0, 1))
    assert game.check_completed_boxes()
    assert game.boxes[0][0] == 0
    assert game.scores[0] == 1


def test_single_move_can_complete_two_boxes(game):
    for move in [("h", 0, 0), ("h", 1, 0), ("v", 0, 0), ("h", 0, 1),
                 ("h", 1, 1), ("v", 0, 2)]:
        apply(game, move)
    assert not game.check_completed_boxes()
    apply(game, ("v", 0, 1))
    assert game.check_completed_boxes()
    assert game.boxes[0][0] == 0
    assert game.boxes[0][1] == 0
    assert game.scores[0] == 2


def test_check_completed_boxes_ignores_owned_boxes(game):
    for move in [("h", 0, 0), ("h", 1, 0), ("v", 0, 0), ("v", 0, 1)]:
        apply(game, move)
    game.check_completed_boxes()
    assert game.check_completed_boxes() is False
    assert game.scores[0] == 1


def test_count_box_edges(game):
    for move in [("h", 0, 0), ("h", 1, 0), ("v", 0, 0), ("h", 0, 1)]:
        apply(game, move)
    assert game.count_box_edges(0, 0) == 3
    assert game.count_box_edges(0, 1) == 1


def test_will_create_third_edge_detects_dangerous_move(game):
    for move in [("h", 0, 0), ("h", 1, 0)]:
        apply(game, move)
    assert game.will_create_third_edge("v", 0, 0)
    assert game.will_create_third_edge("v", 0, 1)


def test_will_create_third_edge_safe_moves(game):
    apply(game, ("h", 0, 0))
    assert not game.will_create_third_edge("h", 0, 1)
    assert not game.will_create_third_edge("v", 0, 0)


def test_will_create_third_edge_ignores_owned_boxes(game):
    for move in [("h", 0, 0), ("h", 1, 0), ("v", 0, 0), ("v", 0, 1)]:
        apply(game, move)
    game.check_completed_boxes()
    assert not game.will_create_third_edge("h", 0, 0)


def test_bot_completes_box_when_possible(game):
    for move in [("h", 0, 0), ("h", 1, 0), ("v", 0, 0)]:
        apply(game, move)
    assert game.bot_move() == ("v", 0, 1)


def test_bot_avoids_creating_third_edge(game):
    random.seed(0)
    for move in [("h", 0, 0), ("h", 1, 0)]:
        apply(game, move)
    for _ in range(20):
        move = game.bot_move()
        assert not game.will_create_third_edge(move[0], move[1], move[2])


def test_bot_returns_none_when_board_full(game):
    for i in range(game.GRID_SIZE + 1):
        for j in range(game.GRID_SIZE):
            apply(game, ("h", i, j))
    for i in range(game.GRID_SIZE):
        for j in range(game.GRID_SIZE + 1):
            apply(game, ("v", i, j))
    assert game.bot_move() is None


def test_count_potential_boxes(game):
    for move in [("h", 0, 0), ("h", 1, 0)]:
        apply(game, move)
    result = game.count_potential_boxes()
    assert result == {"boxes_with_3_edges": 0, "total_potential_boxes": 0}
    apply(game, ("v", 0, 0))
    result = game.count_potential_boxes()
    assert result == {"boxes_with_3_edges": 1, "total_potential_boxes": 1}


def test_get_line_clicked_maps_horizontal_line(game):
    assert game.get_line_clicked((150, 100)) == ("h", 0, 0)
    assert game.get_line_clicked((150, 200)) == ("h", 1, 0)


def test_get_line_clicked_maps_vertical_line(game):
    assert game.get_line_clicked((100, 150)) == ("v", 0, 0)
    assert game.get_line_clicked((200, 150)) == ("v", 0, 1)


def test_get_line_clicked_ignores_occupied_line(game):
    apply(game, ("h", 0, 0))
    assert game.get_line_clicked((150, 100)) is None


def test_get_line_clicked_returns_none_outside_board(game):
    assert game.get_line_clicked((10, 10)) is None
    assert game.get_line_clicked((590, 590)) is None


def test_full_game_invariants(game):
    random.seed(42)
    while game.lines_drawn < game.total_lines:
        move = game.bot_move()
        apply(game, move)
        completed = game.check_completed_boxes()
        if not completed:
            game.current_player = 1 - game.current_player
    assert game.lines_drawn == game.total_lines
    assert sum(game.scores) == game.GRID_SIZE * game.GRID_SIZE
    assert all(cell is not None for row in game.boxes for cell in row)
    assert all(
        game.horizontal_lines[i][j] is not None
        for i in range(game.GRID_SIZE + 1)
        for j in range(game.GRID_SIZE)
    )
    assert all(
        game.vertical_lines[i][j] is not None
        for i in range(game.GRID_SIZE)
        for j in range(game.GRID_SIZE + 1)
    )
