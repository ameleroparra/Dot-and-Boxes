import pytest

mlflow = pytest.importorskip("mlflow", reason="mlflow not installed")


def test_default_tracking_uri_is_database_backend():
    from evaluate_model import DEFAULT_MLFLOW_URI
    from train import DEFAULT_MLFLOW_URI as train_uri

    assert train_uri.startswith("sqlite:///")
    assert DEFAULT_MLFLOW_URI == train_uri


def test_sqlite_backend_accepts_full_run_workflow(tmp_path):
    """
    Reproduces the exact MLflow calls train.py makes, against a sqlite backend.
    Guards against MLflow version changes breaking the tracking setup (the
    file-store deprecation that broke the first server run is this class of bug).
    """
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("dots-and-boxes-test")

    with mlflow.start_run(run_name="wiring-test") as run:
        mlflow.log_params({"lora_r": 32, "learning_rate": 2e-4, "data_raw_md5": "abc123"})
        mlflow.log_metrics({"loss": 1.23, "eval_loss": 1.10}, step=1)
        run_id = run.info.run_id

    runs = mlflow.search_runs(experiment_ids=[mlflow.get_experiment_by_name("dots-and-boxes-test").experiment_id])
    assert len(runs) == 1
    stored = runs.iloc[0]
    assert stored["run_id"] == run_id
    assert stored["params.lora_r"] == "32"
    assert stored["params.data_raw_md5"] == "abc123"
    assert stored["metrics.loss"] == 1.23
    assert stored["metrics.eval_loss"] == 1.10
