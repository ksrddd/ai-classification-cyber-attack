"""Regression coverage for repeatable CICIDS2017 training across seeds."""

from __future__ import annotations

from pathlib import Path

import pytest

import main as driver
import train
from src.config.constants import RANDOM_STATE


@pytest.mark.parametrize("seed", [41, 43, 44, 45])
def test_driver_forwards_seed_and_run_name(monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    captured: list[str] = []

    def fake_train(argv: list[str]) -> int:
        captured.extend(argv)
        return 0

    monkeypatch.setattr(train, "main", fake_train)
    args = driver.build_parser().parse_args(
        ["--stage", "train", "--seed", str(seed), "--run-name", f"seed{seed}"]
    )
    assert driver._run_latest_train(args) == 0
    parsed = train.parse_args(captured)
    assert parsed["seed"] == seed
    assert parsed["run_name"] == f"seed{seed}"
    assert parsed["split_manifest"] == driver.DEFAULT_SPLIT_MANIFEST


@pytest.mark.parametrize(
    "tokens", [["--seed"], ["--seed", "abc"], ["--seed", "-1"], ["--seed", str(2**32)]]
)
def test_invalid_seed_fails_before_training(tokens: list[str]) -> None:
    with pytest.raises(SystemExit, match="--seed"):
        train.parse_args(tokens)


@pytest.mark.parametrize(
    ("argv", "seed", "run_name"),
    [
        ([], RANDOM_STATE, "latest"),
        (["--seed", "41"], 41, "latest_seed41"),
        (["--seed", "43"], 43, "latest_seed43"),
        (["--seed", "44"], 44, "latest_seed44"),
        (["--seed", "45"], 45, "latest_seed45"),
        (["--seed", "0"], 0, "latest_seed0"),
        (["--seed", "45", "--run-name", "custom"], 45, "custom"),
    ],
)
def test_seed_reaches_training_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    argv: list[str],
    seed: int,
    run_name: str,
) -> None:
    class ConfigCapturedError(Exception):
        pass

    def capture_config(cfg: dict, *, force: bool) -> None:
        assert cfg["random_state"] == seed
        assert cfg["run_name"] == run_name
        raise ConfigCapturedError

    monkeypatch.setitem(train.CONFIG, "results_root", tmp_path)
    monkeypatch.setattr(train, "load_and_clean_cached", capture_config)
    try:
        with pytest.raises(ConfigCapturedError):
            train.main(argv)
    finally:
        train.set_seeds(RANDOM_STATE)


@pytest.mark.parametrize("seed", [41, 43, 44, 45])
@pytest.mark.parametrize("model_name", train.CONFIG["models"])
def test_seed_invalidates_old_models_and_checkpoints(seed: int, model_name: str) -> None:
    baseline = dict(train.CONFIG)
    changed = {**baseline, "random_state": seed}
    saved = train._imbalance_metadata(baseline, model_name)
    assert train._imbalance_config_matches(saved, baseline, model_name)
    assert not train._imbalance_config_matches(saved, changed, model_name)
    assert train._checkpoint_signature(baseline, model_name) != train._checkpoint_signature(
        changed, model_name
    )
    pipeline = train.build_pipeline(model_name, 9, seed)
    model_seeds = [
        value
        for name, value in pipeline.get_params(deep=True).items()
        if name.endswith(("random_state", "random_seed")) and value is not None
    ]
    assert model_seeds
    assert all(value == seed for value in model_seeds)
