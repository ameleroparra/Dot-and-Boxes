import argparse
import json
import os
import subprocess
from pathlib import Path

DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
DEFAULT_MLFLOW_URI = "sqlite:///mlflow.db"
BASE_DIR = Path(__file__).resolve().parent


def dvc_data_revision(base_dir=BASE_DIR):
    """Read the MD5 snapshot ids of the DVC-tracked data pointers."""
    revisions = {}
    for name in ("raw", "prepared"):
        pointer = base_dir / "data" / f"{name}.dvc"
        if pointer.exists():
            with open(pointer, encoding="utf-8") as f:
                for line in f:
                    if "md5:" in line:
                        revisions[f"data_{name}_md5"] = line.split("md5:")[1].strip()
                        break
    return revisions


def dataset_info_params(info_path=BASE_DIR / "data" / "prepared" / "dataset_info.json"):
    """Read the dataset build info (seed, sizes) written by prepare_dataset.py."""
    if not info_path.exists():
        return {}
    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)
    params = {
        "dataset_seed": info.get("dataset_seed"),
        "dataset_total_games": info.get("total_games"),
        "dataset_total_examples": info.get("total_examples"),
    }
    return {k: v for k, v in params.items() if v is not None}


def git_commit(repo_dir=BASE_DIR):
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def load_json_dataset(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    stats = {
        "examples": len(data),
        "games": len({ex["meta"]["game_id"] for ex in data}),
        "completions": sum(1 for ex in data if ex["meta"]["category"] == "completion"),
        "safe": sum(1 for ex in data if ex["meta"]["category"] == "safe"),
    }
    return data, stats


def multimodal_collator_factory(processor, base_dir=BASE_DIR):
    from PIL import Image

    def collate(batch):
        images = []
        full_texts = []
        prompt_texts = []
        for sample in batch:
            msgs = sample["messages"]
            pil_img = None
            for content_item in msgs[0]["content"]:
                if content_item.get("type") == "image":
                    img_path = Path(content_item.get("image"))
                    if not img_path.is_absolute():
                        img_path = (base_dir / img_path).resolve()
                    pil_img = Image.open(img_path).convert("RGB")
                    content_item["image"] = pil_img
                    break
            images.append(pil_img)
            full_texts.append(
                processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            )
            prompt_texts.append(
                processor.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            )

        full_out = processor(text=full_texts, images=images, return_tensors="pt", padding=True)
        prompt_out = processor(text=prompt_texts, images=images, return_tensors="pt", padding=True)
        labels = full_out["input_ids"].clone()
        for i, length in enumerate(prompt_out["attention_mask"].sum(dim=1).tolist()):
            labels[i, : int(length)] = -100

        batch_out = dict(full_out)
        batch_out["labels"] = labels
        return batch_out

    return collate


def mlflow_logging_callback():
    import mlflow
    from transformers import TrainerCallback

    class _Callback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                mlflow.log_metrics(
                    {k: v for k, v in logs.items() if isinstance(v, (int, float))},
                    step=state.global_step,
                )

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if metrics:
                mlflow.log_metrics(
                    {f"eval_{k}": v for k, v in metrics.items() if isinstance(v, (int, float))},
                    step=state.global_step,
                )

    return _Callback()

def next_checkpoint_dir(checkpoints_dir):
    seq = 0
    while (Path(checkpoints_dir) / f"lora_{seq}").exists():
        seq += 1
    return Path(checkpoints_dir) / f"lora_{seq}"


def train(args):
    import mlflow
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        Trainer,
        TrainingArguments,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bf16 = device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    print(f"Device: {device}, BF16: {bf16}")

    train_dataset, train_stats = load_json_dataset(args.train_file)
    eval_dataset, eval_stats = load_json_dataset(args.eval_file)
    print(f"Train: {train_stats} | Eval: {eval_stats}")

    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16 if bf16 else (torch.float16 if device == "cuda" else torch.float32),
        device_map="auto",
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    output_dir = Path(args.output_dir) if args.output_dir else next_checkpoint_dir(BASE_DIR / "checkpoints")
    output_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=f"lora_r{args.lora_r}_lr{args.learning_rate}_ep{args.epochs}") as run:
        params = {
            "model_id": args.model_id,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "learning_rate": args.learning_rate,
            "epochs": args.epochs,
            "max_steps": args.max_steps,
            "per_device_train_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.grad_accum,
            "seed": args.seed,
            "train_file": args.train_file,
            "eval_file": args.eval_file,
            "train_examples": train_stats["examples"],
            "train_games": train_stats["games"],
            "train_completions": train_stats["completions"],
            "train_safe": train_stats["safe"],
            "eval_examples": eval_stats["examples"],
            "eval_games": eval_stats["games"],
            "git_commit": git_commit(),
            "output_dir": str(output_dir),
        }
        params.update(dvc_data_revision())
        params.update(dataset_info_params())
        mlflow.log_params(params)

        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=args.epochs,
            max_steps=args.max_steps if args.max_steps > 0 else -1,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.learning_rate,
            logging_steps=args.logging_steps,
            eval_strategy="steps",
            eval_steps=args.eval_steps,
            save_strategy="epoch" if args.max_steps <= 0 else "no",
            bf16=bf16,
            fp16=(not bf16 and device == "cuda"),
            remove_unused_columns=False,
            dataloader_num_workers=2,
            report_to=[],
            seed=args.seed,
            activation_checkpointing=False,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=multimodal_collator_factory(processor),
            callbacks=[mlflow_logging_callback()],
        )

        train_result = trainer.train()
        trainer.save_model(str(output_dir))
        processor.save_pretrained(str(output_dir))

        mlflow.log_metrics({k: v for k, v in train_result.metrics.items() if isinstance(v, (int, float))})
        results = {"metrics": train_result.metrics, "output_dir": str(output_dir), "mlflow_run_id": run.info.run_id}
        with open(output_dir / "train_results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        mlflow.log_artifact(str(output_dir / "train_results.json"))
        print(f"Training done. Adapter saved to {output_dir}")
        print(f"MLflow run: {run.info.run_id} (experiment '{args.experiment}')")
    return output_dir


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA fine-tuning of Qwen3-VL for Dots and Boxes")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--train-file", default=str(BASE_DIR / "data" / "prepared" / "dataset_train.json"))
    parser.add_argument("--eval-file", default=str(BASE_DIR / "data" / "prepared" / "dataset_eval.json"))
    parser.add_argument("--output-dir", default=None, help="defaults to checkpoints/lora_<next>")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0, help="override epochs for quick test runs")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--mlflow-uri", default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_MLFLOW_URI))
    parser.add_argument("--experiment", default="dots-and-boxes")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
