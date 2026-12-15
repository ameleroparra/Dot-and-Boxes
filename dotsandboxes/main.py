import os
import random
import sys

import pygame

from .game import Game
from .recorder import GameRecorder
from .render import Renderer

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(SCRIPT_DIR, "data", "raw")


def play_move(game, move, renderer, recorder):
    if move is None or not game.is_valid_move(move):
        return
    game.apply_move(move)
    completed = game.check_completed_boxes()
    renderer.draw(game)
    if recorder:
        recorder.save_turn(renderer.screen, game, last_move=move, completed_this_turn=completed)
    if not completed:
        game.current_player = 1 - game.current_player


def vlm_turn(vlm, game, renderer, recorder):
    json_path = os.path.join(
        recorder.data_dir, f"game_{recorder.game_id}", f"turn_{recorder.turn:03}.json"
    )
    move = vlm.get_move(recorder.last_screenshot, json_path)
    if move is None:
        print("VLM failed to return a move, falling back to a random move")
    elif not game.is_valid_move(move):
        print(f"Invalid VLM move: {move[0]} {move[1]} {move[2]}, falling back to a random move")
        move = None
    if move is None:
        move = random.choice(game.available_moves())
    play_move(game, move, renderer, recorder)


def run_game(renderer, mode):
    game = Game()
    recorder = GameRecorder(DATA_DIR)

    vlm = None
    if mode == "BotvVLM":
        from vlm import VLM

        vlm = VLM()

    clock = pygame.time.Clock()
    renderer.draw(game)
    if recorder:
        recorder.save_turn(renderer.screen, game)

    while not game.is_finished:
        renderer.draw(game)

        if mode == "BotvVLM" and game.current_player == 0:
            pygame.time.wait(300)
            play_move(game, game.bot_move(), renderer, recorder)
        elif mode == "BotvVLM" and game.current_player == 1:
            pygame.time.wait(500)
            vlm_turn(vlm, game, renderer, recorder)
        elif mode == "1vBot" and game.current_player == 1:
            pygame.time.wait(300)
            play_move(game, game.bot_move(), renderer, recorder)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            elif (
                event.type == pygame.MOUSEBUTTONDOWN
                and (mode == "1v1" or (mode == "1vBot" and game.current_player == 0))
            ):
                move = renderer.get_line_clicked(game, event.pos)
                if move:
                    play_move(game, move, renderer, recorder)

        clock.tick(30)

    renderer.draw(game)
    pygame.time.wait(1000)
    print("Game Over!")
    print(f"Final Scores → Red: {game.scores[0]}, Blue: {game.scores[1]}")
    if recorder:
        recorder.save_turn(renderer.screen, game)


def main():
    renderer = Renderer()
    try:
        mode = renderer.run_menu()
        if mode is not None:
            run_game(renderer, mode)
    finally:
        pygame.quit()


if __name__ == "__main__":
    sys.exit(main())
