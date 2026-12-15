import pytest

from evaluate_model import classify, evaluate


def make_example(good, third_edge, available, target):
    return {
        "messages": [
            {"role": "user", "content": [{"type": "image", "image": "x.png"}, {"type": "text", "text": "p"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "t"}]},
        ],
        "meta": {
            "game_id": 1,
            "turn": 1,
            "target": target,
            "good_moves": good,
            "third_edge_moves": third_edge,
            "available_moves": available,
        },
    }


def test_classify_good_move():
    example = make_example([["h", 0, 1]], [["v", 0, 0]], [["h", 0, 1], ["v", 0, 0]], ["h", 0, 1])
    outcome, move = classify(example, "h 0 1")
    assert outcome == "good"
    assert move == ["h", 0, 1]


def test_classify_unsafe_move():
    example = make_example([["h", 0, 1]], [["v", 0, 0]], [["h", 0, 1], ["v", 0, 0]], ["h", 0, 1])
    outcome, _ = classify(example, "v 0 0")
    assert outcome == "unsafe"


def test_classify_invalid_move():
    example = make_example([["h", 0, 1]], [], [["h", 0, 1]], ["h", 0, 1])
    outcome, _ = classify(example, "v 3 4")
    assert outcome == "invalid"


def test_classify_parse_error():
    example = make_example([["h", 0, 1]], [], [["h", 0, 1]], ["h", 0, 1])
    outcome, move = classify(example, "I cannot decide")
    assert outcome == "parse_error"
    assert move is None


def test_classify_other_legal_move():
    example = make_example([["h", 0, 1]], [["v", 0, 0]], [["h", 0, 1], ["h", 0, 2], ["v", 0, 0]], ["h", 0, 1])
    outcome, _ = classify(example, "h 0 2")
    assert outcome == "other"


def test_classify_counts_list_format_as_parse_error():
    example = make_example([["h", 0, 1]], [], [["h", 0, 1]], ["h", 0, 1])
    outcome, move = classify(example, "['h', 0, 1]")
    assert outcome == "parse_error"
    assert move is None


def test_evaluate_counts_and_rates():
    examples = [
        make_example([["h", 0, 1]], [], [["h", 0, 1]], ["h", 0, 1]),
        make_example([["h", 0, 1]], [["v", 0, 0]], [["h", 0, 1], ["v", 0, 0]], ["h", 0, 1]),
        make_example([["h", 0, 1]], [], [["h", 0, 1]], ["h", 0, 1]),
    ]
    predictions = ["h 0 1", "v 0 0", "garbage"]
    results = evaluate(examples, lambda ex: predictions.pop(0))

    assert results["total"] == 3
    assert results["good_move_rate"] == pytest.approx(1 / 3)
    assert results["unsafe_move_rate"] == pytest.approx(1 / 3)
    assert results["parse_error_rate"] == pytest.approx(1 / 3)
    assert results["exact_match_rate"] == pytest.approx(1 / 3)
    assert results["outcome_counts"] == {"good": 1, "unsafe": 1, "parse_error": 1}
    assert len(results["failures"]) == 2


def test_evaluate_empty_split():
    results = evaluate([], lambda ex: "h 0 1")
    assert results["total"] == 0
    assert results["good_move_rate"] == 0.0
