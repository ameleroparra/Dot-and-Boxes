# Dots and Boxes — VLM Player

A Dots and Boxes game (4x4) where a fine-tuned Qwen3-VL-4B vision-language model plays against a heuristic bot or the human player. Game states are recorded as screenshots + JSON, used to build a training dataset, and model experiments are tracked with MLflow. Data is versioned with DVC, and CI runs lint + tests on every push.

## Project structure

```
dotsandboxes/          Game package
├── game.py            Pure game logic (board, moves, bot strategy, good/bad move sets)
├── render.py          Pygame rendering (menu, board)
├── recorder.py        Screenshot + JSON game-state recording
├── main.py            Game loop / entry point
└── simulate.py        Headless bot-vs-bot game simulation

main.py                Thin entry point (python main.py)
prompts.py             Shared prompt builder + move parser (used by training, eval and gameplay)
prepare_dataset.py     Builds the training dataset from recorded games
train.py               LoRA fine-tuning with MLflow tracking
evaluate_model.py      Strategy-aware evaluation of a fine-tuned model
vlm.py                 Qwen3-VL inference wrapper for gameplay
tests/                 Test suite (pytest, runs headless)
.github/workflows/     CI: ruff lint + tests on every push
```

## Environment

```bash
# Windows
python -m venv env
.\env\Scripts\Activate.ps1
pip install -r requirements.txt

# Linux
python -m venv env
source env/bin/activate
pip install -r requirements.txt
```

## Playing & recording

Run the game:

```bash
python main.py
```

All modes record every turn to `data/raw/game_{id}/turn_{turn}.png` + `.json`.

Simulate games headless (bot vs bot, no window):

```bash
python -m dotsandboxes.simulate --games 100 --seed 42 --out data/raw
```

`--seed` makes the bots' randomness reproducible; omit it for random games.

## Dataset

```bash
python prepare_dataset.py --raw data/raw --seed 42
```

Produces `data/prepared/dataset_{train,eval,test}.json`. Design decisions:

- **Per-game split** — all turns of one game stay in one split (no data leakage)
- **Targets are sampled from the good-move set** of each position, not from a single recorded action:
  - if a box can be completed, good = all completing moves (completing scores a point *and* grants an extra turn, so it is always the right decision — even if the same edge creates a third edge on another box)
  - otherwise good = all moves that do not create a third edge
- Each example carries `meta` with `game_id`, `turn`, `category` (`completion`/`safe`), `target`, `good_moves`, `third_edge_moves`, `available_moves`
- Prompt and answer format are shared with inference via `prompts.py` (single source of truth): the model always answers `h ROW COL` or `v ROW COL`

## Training

```bash
# quick smoke run (minutes)
python train.py --max-steps 5 --eval-steps 5

# full baseline
python train.py
```

LoRA fine-tuning of `Qwen/Qwen3-VL-4B-Instruct` (default r=32, alpha=64, all attention + MLP projections, ~1.5% of parameters). Every run logs to MLflow: hyperparameters, dataset composition, **DVC data revisions** (`data_raw_md5`, `data_prepared_md5`), git commit, live loss curves, and the final metrics. The adapter is saved to `checkpoints/lora_<N>`.

## Evaluation

```bash
python evaluate_model.py --adapter-path checkpoints/lora_< N > --mlflow-run-id < run_id >
```

Metrics measure strategy, not mimicry:

| Metric | Meaning |
|---|---|
| `good_move_rate` | prediction is in the position's good-move set (headline metric — any good move counts) |
| `unsafe_move_rate` | prediction creates a third edge **and** does not complete a box |
| `invalid_rate` | prediction is not a legal move in that position |
| `parse_error_rate` | output could not be parsed as a move |
| `exact_match_rate` | prediction equals the sampled training target (diagnostic only) |

Outputs: `evaluation_results.json` (summary + rates by position category + most-predicted moves) and `evaluation_predictions.json` (one row per test example for detailed analysis). Both are attached to the MLflow run when `--mlflow-run-id` is given.

## Data versioning (DVC)

`data/raw`, `data/prepared` and `checkpoints/` are versioned with [DVC](https://dvc.org); git tracks only the `.dvc` pointer files.

```bash
dvc status                       # verify data matches the pointers
dvc add data/raw data/prepared   # after generating new games / datasets
git add *.dvc && git commit      # record the new data version
dvc push                         # after a remote is configured
```

On another machine (e.g. the training server):

```bash
git clone < repo > && cd Dot-and-Boxes
pip install -r requirements.txt
dvc checkout                     # restore data from the local DVC cache
```

## Experiment tracking (MLflow)

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000 \
  --allowed-hosts "localhost,127.0.0.1,<your-host>" \
  --cors-allowed-origins "https://<your-host>"
```

Runs are stored in `mlflow.db` (SQLite). When accessing the UI through a proxy (e.g. JupyterHub), the host must be whitelisted in both flags.

## CI

`.github/workflows/tests.yml` runs `ruff check .` and the full pytest suite on every push and pull request. The tests are headless (no display, no GPU, no data required) by design.
