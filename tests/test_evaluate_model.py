import pytest

from evaluate_model import classify, evaluate


def make_example(good, third_edge, available, target, category="safe"):
    return {
        "messages": [
            {"role": "user", "content": [{"type": "image", "image": "x.png"}, {"type": "text", "text": "p"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "t"}]},
        ],
        "meta": {
            "game_id": 1,
            "turn": 1,
            "category": category,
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


def test_classify_completing_move_is_never_unsafe():
    example = make_example(
        good=[["h", 1, 3]],
        third_edge=[["h", 1, 3]],
        available=[["h", 1, 3], ["h", 0, 2]],
        target=["h", 1, 3],
    )
    outcome, move = classify(example, "h 1 3")
    assert outcome == "good"
    assert move == ["h", 1, 3]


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
    assert results["predictions"] == []


def test_evaluate_logs_every_prediction():
    examples = [
        make_example([["h", 0, 1]], [], [["h", 0, 1]], ["h", 0, 1]),
        make_example([["h", 0, 1]], [["v", 0, 0]], [["h", 0, 1], ["v", 0, 0]], ["h", 0, 1]),
    ]
    predictions = ["h 0 1", "v 0 0"]
    results = evaluate(examples, lambda ex: predictions.pop(0))

    assert len(results["predictions"]) == 2
    first, second = results["predictions"]
    assert first["outcome"] == "good"
    assert first["parsed_move"] == ["h", 0, 1]
    assert first["category"] == "safe"
    assert first["target"] == ["h", 0, 1]
    assert second["outcome"] == "unsafe"
    assert second["parsed_move"] == ["v", 0, 0]


def test_evaluate_category_rates():
    completion_example = make_example(
        good=[["h", 1, 3]], third_edge=[["h", 1, 3]],
        available=[["h", 1, 3]], target=["h", 1, 3],
        category="completion",
    )
    safe_example = make_example([["h", 0, 1]], [["v", 0, 0]], [["h", 0, 1], ["v", 0, 0]], ["h", 0, 1])

    stub_predictions = ["h 1 3", "v 0 0"]
    results = evaluate(
        [completion_example, safe_example],
        lambda ex: stub_predictions.pop(0),
    )

    assert results["by_category"]["completion"]["good_move_rate"] == 1.0
    assert results["by_category"]["safe"]["good_move_rate"] == 0.0
    assert results["by_category"]["safe"]["unsafe_move_rate"] == 1.0


def test_evaluate_move_frequencies():
    examples = [make_example([["h", 0, 1]], [], [["h", 0, 1]], ["h", 0, 1]) for _ in range(3)]
    results = evaluate(examples, lambda ex: "h 0 1")
    assert results["most_predicted_moves"][0] == {"move": "h 0 1", "count": 3}
