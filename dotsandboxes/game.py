import random

GRID_SIZE = 4
TOTAL_LINES = (GRID_SIZE + 1) * GRID_SIZE + GRID_SIZE * (GRID_SIZE + 1)


class Game:
    def __init__(self, grid_size=GRID_SIZE, rng=None):
        self.rng = rng or random.Random()
        self.grid_size = grid_size
        self.horizontal_lines = [[None] * grid_size for _ in range(grid_size + 1)]
        self.vertical_lines = [[None] * (grid_size + 1) for _ in range(grid_size)]
        self.boxes = [[None] * grid_size for _ in range(grid_size)]
        self.scores = [0, 0]
        self.current_player = 0
        self.total_lines = (grid_size + 1) * grid_size + grid_size * (grid_size + 1)
        self.lines_drawn = 0

    @property
    def is_finished(self):
        return self.lines_drawn == self.total_lines

    def available_moves(self):
        moves = []
        for i in range(self.grid_size + 1):
            for j in range(self.grid_size):
                if self.horizontal_lines[i][j] is None:
                    moves.append(("h", i, j))
        for i in range(self.grid_size):
            for j in range(self.grid_size + 1):
                if self.vertical_lines[i][j] is None:
                    moves.append(("v", i, j))
        return moves

    def is_valid_move(self, move):
        if move is None:
            return False
        try:
            line_type, i, j = move
        except (TypeError, ValueError):
            return False
        if line_type not in ("h", "v"):
            return False
        if line_type == "h":
            if 0 <= i <= self.grid_size and 0 <= j < self.grid_size:
                return self.horizontal_lines[i][j] is None
            return False
        if 0 <= i < self.grid_size and 0 <= j <= self.grid_size:
            return self.vertical_lines[i][j] is None
        return False

    def apply_move(self, move):
        line_type, i, j = move
        if line_type == "h":
            self.horizontal_lines[i][j] = self.current_player
        else:
            self.vertical_lines[i][j] = self.current_player
        self.lines_drawn += 1

    def undo_move(self, move):
        line_type, i, j = move
        if line_type == "h":
            self.horizontal_lines[i][j] = None
        else:
            self.vertical_lines[i][j] = None
        self.lines_drawn -= 1

    def check_completed_boxes(self):
        completed = False
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if self.boxes[i][j] is None and self._box_complete(i, j):
                    self.boxes[i][j] = self.current_player
                    self.scores[self.current_player] += 1
                    completed = True
        return completed

    def _box_complete(self, i, j):
        return (
            self.horizontal_lines[i][j] is not None
            and self.horizontal_lines[i + 1][j] is not None
            and self.vertical_lines[i][j] is not None
            and self.vertical_lines[i][j + 1] is not None
        )

    def count_box_edges(self, i, j):
        count = 0
        if self.horizontal_lines[i][j] is not None:
            count += 1
        if self.horizontal_lines[i + 1][j] is not None:
            count += 1
        if self.vertical_lines[i][j] is not None:
            count += 1
        if self.vertical_lines[i][j + 1] is not None:
            count += 1
        return count

    def will_create_third_edge(self, move):
        line_type, i, j = move
        if line_type == "h":
            affected_boxes = [(i - 1, j), (i, j)]
        else:
            affected_boxes = [(i, j - 1), (i, j)]
        for bi, bj in affected_boxes:
            if (
                0 <= bi < self.grid_size
                and 0 <= bj < self.grid_size
                and self.boxes[bi][bj] is None
                and self.count_box_edges(bi, bj) + 1 == 3
            ):
                return True
        return False

    def bot_move(self):
        good = self.good_moves()
        if not good:
            available = self.available_moves()
            return self.rng.choice(available) if available else None
        return self.rng.choice(good)

    def completing_moves(self):
        moves = []
        for move in self.available_moves():
            self.apply_move(move)
            completes = any(
                self.boxes[bi][bj] is None and self._box_complete(bi, bj)
                for bi in range(self.grid_size)
                for bj in range(self.grid_size)
            )
            self.undo_move(move)
            if completes:
                moves.append(move)
        return moves

    def third_edge_moves(self):
        return [move for move in self.available_moves() if self.will_create_third_edge(move)]

    def safe_moves(self):
        return [move for move in self.available_moves() if not self.will_create_third_edge(move)]

    def good_moves(self):
        completing = self.completing_moves()
        return completing if completing else self.safe_moves()

    def count_potential_boxes(self):
        two_edges = 0
        three_edges = 0
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if self.boxes[i][j] is None:
                    edges = self.count_box_edges(i, j)
                    if edges == 2:
                        two_edges += 1
                    elif edges == 3:
                        three_edges += 1
        return {
            "boxes_with_2_edges": two_edges,
            "boxes_with_3_edges": three_edges,
        }
