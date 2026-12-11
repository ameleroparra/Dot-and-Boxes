import json
import os

import pygame


class GameRecorder:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.game_id = self._next_game_id()
        self.turn = 0
        self.last_screenshot = None

    def _next_game_id(self):
        if not os.path.exists(self.data_dir):
            return 1
        game_numbers = []
        for name in os.listdir(self.data_dir):
            if not name.startswith("game_") or not os.path.isdir(os.path.join(self.data_dir, name)):
                continue
            try:
                game_numbers.append(int(name.split("_")[1]))
            except (IndexError, ValueError):
                continue
        return max(game_numbers) + 1 if game_numbers else 1

    def save_turn(self, screen, game, last_move=None, completed_this_turn=False):
        self.turn += 1
        game_dir = os.path.join(self.data_dir, f"game_{self.game_id}")
        os.makedirs(game_dir, exist_ok=True)

        screenshot_path = os.path.join(game_dir, f"turn_{self.turn:03}.png")
        pygame.image.save(screen, screenshot_path)
        self.last_screenshot = screenshot_path

        self._save_state(game, last_move, completed_this_turn)
        return screenshot_path

    def _save_state(self, game, last_move, completed_this_turn):
        state = {
            "game_id": self.game_id,
            "turn": self.turn,
            "screenshot": f"data/raw/game_{self.game_id}/turn_{self.turn:03}.png",
            "current_player": game.current_player,
            "player_names": {0: "red", 1: "blue"},
            "scores": {"red": game.scores[0], "blue": game.scores[1]},
            "board_state": {
                "grid_size": game.grid_size,
                "horizontal_lines": [
                    [1 if cell is not None else 0 for cell in row] for row in game.horizontal_lines
                ],
                "vertical_lines": [
                    [1 if cell is not None else 0 for cell in row] for row in game.vertical_lines
                ],
                "box_owners": game.boxes,
            },
            "move_info": {
                "available_moves": game.available_moves(),
                "total_possible_moves": game.total_lines,
                "moves_made": game.lines_drawn,
                "remaining_moves": game.total_lines - game.lines_drawn,
            },
            "move_taken": last_move,
            "strategy_info": {
                "completed_boxes_this_turn": completed_this_turn,
                "potential_boxes": game.count_potential_boxes(),
                "game_phase": (
                    "early"
                    if game.lines_drawn < game.total_lines * 0.3
                    else "mid" if game.lines_drawn < game.total_lines * 0.7 else "late"
                ),
                "score_difference": abs(game.scores[0] - game.scores[1]),
                "is_winning": game.scores[game.current_player] > game.scores[1 - game.current_player],
            },
            "result": {
                "game_completed": game.is_finished,
                "final_scores": None,
                "winner": None,
            },
        }

        if game.is_finished:
            state["result"]["final_scores"] = {"red": game.scores[0], "blue": game.scores[1]}
            if game.scores[0] > game.scores[1]:
                state["result"]["winner"] = 0
            elif game.scores[1] > game.scores[0]:
                state["result"]["winner"] = 1
            else:
                state["result"]["winner"] = "tie"

        state_path = os.path.join(self.data_dir, f"game_{self.game_id}", f"turn_{self.turn:03}.json")
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
