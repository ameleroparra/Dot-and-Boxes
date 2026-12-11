import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame
import pytest

from dotsandboxes.game import Game

pygame.init()


@pytest.fixture()
def game():
    return Game()


@pytest.fixture()
def screen():
    return pygame.Surface((600, 600))


@pytest.fixture()
def renderer():
    from dotsandboxes.render import Renderer

    return Renderer()
