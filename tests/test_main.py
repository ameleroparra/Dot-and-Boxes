import pytest

import pygame

from dotsandboxes.game import Game
from dotsandboxes.main import play_move


class StubRenderer:
    def __init__(self):
        self.draw_calls = 0
        self.screen = pygame.Surface((600, 600))

    def draw(self, game):
        self.draw_calls += 1


class StubRecorder:
    def __init__(self):
        self.calls = []

    def save_turn(self, screen, game, last_move=None, completed_this_turn=False):
        self.calls.append((last_move, completed_this_turn))


def test_play_move_applies_and_switches_player():
    game = Game()
    renderer = StubRenderer()
    recorder = StubRecorder()

    play_move(game, ("h", 0, 0), renderer, recorder)

    assert game.horizontal_lines[0][0] == 0
    assert game.lines_drawn == 1
    assert game.current_player == 1
    assert renderer.draw_calls == 1
    assert recorder.calls == [(("h", 0, 0), False)]


def test_play_move_keeps_player_after_box_completion():
    game = Game()
    for move in [("h", 0, 0), ("h", 1, 0), ("v", 0, 0)]:
        game.apply_move(move)
    renderer = StubRenderer()
    recorder = StubRecorder()

    play_move(game, ("v", 0, 1), renderer, recorder)

    assert game.scores[0] == 1
    assert game.current_player == 0
    assert recorder.calls == [(("v", 0, 1), True)]


def test_play_move_ignores_invalid_move():
    game = Game()
    renderer = StubRenderer()
    recorder = StubRecorder()

    play_move(game, ("h", 0, 0), renderer, recorder)
    play_move(game, ("h", 0, 0), renderer, recorder)
    play_move(game, None, renderer, recorder)
    play_move(game, ("x", 9, 9), renderer, recorder)

    assert game.lines_drawn == 1
    assert len(recorder.calls) == 1
