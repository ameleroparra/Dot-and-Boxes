import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pytest

import main


@pytest.fixture()
def game():
    main.horizontal_lines = [
        [None] * main.GRID_SIZE for _ in range(main.GRID_SIZE + 1)
    ]
    main.vertical_lines = [
        [None] * (main.GRID_SIZE + 1) for _ in range(main.GRID_SIZE)
    ]
    main.boxes = [[None] * main.GRID_SIZE for _ in range(main.GRID_SIZE)]
    main.scores = [0, 0]
    main.current_player = 0
    main.lines_drawn = 0
    return main
