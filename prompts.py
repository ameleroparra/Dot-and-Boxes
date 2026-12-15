import re

MOVE_PATTERN = re.compile(r"\b([hv])\s+(\d+)\s+(\d+)\b")

STRATEGY_TEXT = (
    "Strategy:\n"
    "1. If you can complete a box (place the fourth edge of a box with three edges), do it.\n"
    "2. Never place an edge that gives an empty box its third edge, unless every available move does.\n"
    "3. Otherwise choose any move that does not create a third edge."
)


def build_prompt(player, available_moves):
    move_lines = "\n".join(f"{m[0]} {m[1]} {m[2]}" for m in available_moves)
    return (
        f"You are the {player} player in a Dots and Boxes game on a 4x4 board.\n"
        "The image shows the current board. Lines are drawn edges between the dots; "
        "you place one new edge per turn.\n"
        "A horizontal edge (h) is described by its row (0 = top to 4 = bottom) and column "
        "(0 = left to 3 = right). A vertical edge (v) is described by its row (0 = top to "
        "3 = bottom) and column (0 = left to 4 = right).\n"
        "\n"
        "Your available moves are:\n"
        f"{move_lines}\n"
        "\n"
        f"{STRATEGY_TEXT}\n"
        "\n"
        "Reply with ONLY one move from the list above, in the format: h ROW COL or v ROW COL"
    )


def parse_move(text):
    if text is None:
        return None
    match = MOVE_PATTERN.search(text.lower())
    if not match:
        return None
    return match.group(1), int(match.group(2)), int(match.group(3))
