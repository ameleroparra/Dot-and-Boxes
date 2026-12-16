"""
Evaluate a fine-tuned LoRA model on the test split.

Metrics measure strategy, not just mimicry:
- good_move_rate:    prediction is in the position's good-move set (headline metric)
- unsafe_move_rate:  prediction creates a third edge (hands the opponent a box)
- invalid_rate:      prediction is not in the available moves list
- parse_error_rate:  output could not be parsed as a move
- exact_match_rate:  prediction equals the sampled training target (diagnostic)
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from prompts import parse_move
from train import DEFAULT_MLFLOW_URI

BASE_DIR = Path(__file__).resolve().parent


def load_finetuned_model(base_model_id, adapter_path):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    print(f"Loading base model {base_model_id} + adapter {adapter_path}")
    model = AutoModelForImageTextToText.from_pretrained(
        base_model_id, dtype=torch.bfloat16, device_map="auto"
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    processor = AutoProcessor.from_pretrained(adapter_path)
    return model, processor


def model_device(model):
    return next(model.parameters()).device


def build_generation_inputs(processor, example, device):
    from PIL import Image

    user_message = example["messages"][0]
    image_path = Path(user_message["content"][0]["image"])
    if not image_path.is_absolute():
        image_path = (BASE_DIR / image_path).resolve()
    image = Image.open(image_path).convert("RGB")

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": user_message["content"][1]["text"]},
        ],
    }]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[image], return_tensors="pt", padding=True)
    return inputs.to(device), image


def make_predict_fn(model, processor, max_new_tokens):
    import torch

    device = model_device(model)

    def predict(example):
        inputs, _ = build_generation_inputs(processor, example, device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        generated = output[0][inputs["input_ids"].shape[1]:]
        return processor.batch_decode(
            [generated], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

    return predict


def classify(example, prediction):
    move = parse_move(prediction)
    meta = example["meta"]
    if move is None:
        return "parse_error", None
    move = list(move)
    if move not in meta["available_moves"]:
        return "invalid", move
    if move in meta["good_moves"]:
        return "good", move
    if move in meta["third_edge_moves"]:
        return "unsafe", move
    return "other", move


def evaluate(examples, predict_fn):
    counts = Counter()
    exact_matches = 0
    predictions_log = []
    failures = []

    for i, example in enumerate(examples):
        prediction = predict_fn(example)
        outcome, move = classify(example, prediction)
        counts[outcome] += 1
        meta = example["meta"]
        predictions_log.append({
            "game_id": meta["game_id"],
            "turn": meta["turn"],
            "category": meta["category"],
            "target": meta["target"],
            "parsed_move": move,
            "outcome": outcome,
            "raw_prediction": prediction[:120],
        })
        if move is not None and move == meta["target"]:
            exact_matches += 1
        if outcome != "good":
            failures.append({
                "index": i,
                "game_id": meta["game_id"],
                "turn": meta["turn"],
                "outcome": outcome,
                "prediction": prediction[:120],
                "parsed_move": move,
                "target": meta["target"],
            })
        if (i + 1) % 50 == 0:
            print(f"Evaluated {i + 1}/{len(examples)}")

    total = len(examples)
    results = {
        "total": total,
        "good_move_rate": counts["good"] / total if total else 0.0,
        "unsafe_move_rate": counts["unsafe"] / total if total else 0.0,
        "invalid_rate": counts["invalid"] / total if total else 0.0,
        "parse_error_rate": counts["parse_error"] / total if total else 0.0,
        "other_rate": counts["other"] / total if total else 0.0,
        "exact_match_rate": exact_matches / total if total else 0.0,
        "outcome_counts": dict(counts),
        "by_category": category_rates(predictions_log),
        "most_predicted_moves": move_frequencies(predictions_log),
        "failures": failures[:25],
        "predictions": predictions_log,
    }
    return results


def category_rates(predictions):
    rates = {}
    for category in ("completion", "safe"):
        rows = [p for p in predictions if p["category"] == category]
        if rows:
            good = sum(1 for p in rows if p["outcome"] == "good")
            rates[category] = {
                "total": len(rows),
                "good_move_rate": good / len(rows),
                "unsafe_move_rate": sum(1 for p in rows if p["outcome"] == "unsafe") / len(rows),
            }
    return rates


def move_frequencies(predictions, top=10):
    counter = Counter(
        f"{p['parsed_move'][0]} {p['parsed_move'][1]} {p['parsed_move'][2]}"
        if p["parsed_move"] else "(unparsed)"
        for p in predictions
    )
    return [{"move": move, "count": count} for move, count in counter.most_common(top)]


def print_results(results):
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    total = results["total"]
    print(f"\nGood-move rate:    {results['good_move_rate'] * 100:.2f}%")
    print(f"Unsafe-move rate:  {results['unsafe_move_rate'] * 100:.2f}%")
    print(f"Invalid rate:      {results['invalid_rate'] * 100:.2f}%")
    print(f"Parse-error rate:  {results['parse_error_rate'] * 100:.2f}%")
    print(f"Exact-match rate:  {results['exact_match_rate'] * 100:.2f}%  (diagnostic)")
    print(f"\nOutcome counts over {total} examples: {results['outcome_counts']}")

    print("\nBy position category:")
    for category, stats in results["by_category"].items():
        print(f"  {category}: {stats['good_move_rate'] * 100:.2f}% good "
              f"({stats['unsafe_move_rate'] * 100:.2f}% unsafe) over {stats['total']} examples")

    print("\nMost predicted moves:")
    for entry in results["most_predicted_moves"][:5]:
        print(f"  {entry['move']}: {entry['count']} times")

    if results["failures"]:
        print("\nFirst failures (up to 5):")
        for f in results["failures"][:5]:
            print(f"  [{f['outcome']}] game {f['game_id']} turn {f['turn']}: "
                  f"parsed={f['parsed_move']} target={f['target']} raw={f['prediction'][:60]!r}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned LoRA model on the test split")
    parser.add_argument("--base-model-id", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--adapter-path", required=True, help="path to the LoRA adapter (checkpoints/lora_N)")
    parser.add_argument("--test-file", default=str(BASE_DIR / "data" / "prepared" / "dataset_test.json"))
    parser.add_argument("--max-examples", type=int, default=0, help="evaluate only the first N examples (0 = all)")
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--output", default=str(BASE_DIR / "evaluation_results.json"))
    parser.add_argument("--mlflow-run-id", default=None, help="log metrics into this existing MLflow run")
    parser.add_argument("--mlflow-uri", default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_MLFLOW_URI))
    args = parser.parse_args()

    with open(args.test_file, encoding="utf-8") as f:
        test_data = json.load(f)
    if args.max_examples > 0:
        test_data = test_data[: args.max_examples]
    print(f"Evaluating {len(test_data)} examples")

    model, processor = load_finetuned_model(args.base_model_id, args.adapter_path)
    results = evaluate(test_data, make_predict_fn(model, processor, args.max_new_tokens))
    print_results(results)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.output}")

    predictions_path = Path(args.output).with_name("evaluation_predictions.json")
    with open(predictions_path, "w", encoding="utf-8") as f:
        json.dump(results["predictions"], f, indent=2)
    print(f"Full prediction log saved to {predictions_path}")

    if args.mlflow_run_id:
        import mlflow

        mlflow.set_tracking_uri(args.mlflow_uri)
        metrics = {
            "test_good_move_rate": results["good_move_rate"],
            "test_unsafe_move_rate": results["unsafe_move_rate"],
            "test_invalid_rate": results["invalid_rate"],
            "test_parse_error_rate": results["parse_error_rate"],
            "test_exact_match_rate": results["exact_match_rate"],
        }
        mlflow.log_metrics(metrics, run_id=args.mlflow_run_id)
        mlflow.log_artifact(args.output, run_id=args.mlflow_run_id)
        mlflow.log_artifact(str(predictions_path), run_id=args.mlflow_run_id)
        print(f"Metrics logged to MLflow run {args.mlflow_run_id}")


if __name__ == "__main__":
    main()
