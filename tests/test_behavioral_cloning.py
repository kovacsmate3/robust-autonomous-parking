"""Real recorded datasets, leakage prevention, seeded fitting and checkpoint round trips."""

from pathlib import Path

import numpy as np
import pytest
import torch
from test_recording import record_episode

from autonomous_parking.agents.bc.policy import load_policy, save_policy, train_bc
from autonomous_parking.data.demonstrations import scenario_hash


def test_train_split_seed_reload_and_validation(tmp_path: Path) -> None:
    episodes = [
        record_episode(tmp_path / f"episode-{seed}.jsonl", seed=seed, success=True, approach=True)
        for seed in (1, 2, 3)
    ]
    episodes.append(episodes[0])  # Repeated attempts remain in the same scenario split.
    policy, history = train_bc(episodes, epochs=30, batch_size=8, allow_synthetic=True)
    repeat, repeated_history = train_bc(episodes, epochs=30, batch_size=8, allow_synthetic=True)
    assert history == repeated_history
    assert min(row["train_mse"] for row in history[1:]) < history[0]["train_mse"]
    assert not set(policy.metadata["train_scenarios"]) & set(
        policy.metadata["validation_scenarios"]
    )
    assert scenario_hash(episodes[0]["header"]["config"], 1) in (
        policy.metadata["train_scenarios"] + policy.metadata["validation_scenarios"]
    )
    observation = episodes[0]["header"]["observation"]
    np.testing.assert_array_equal(policy.predict(observation), repeat.predict(observation))
    assert np.all(abs(policy.predict(observation)) <= 1)
    checkpoint = tmp_path / "model.pt"
    save_policy(policy, checkpoint, history)
    restored = load_policy(checkpoint)
    np.testing.assert_array_equal(restored.predict(observation), policy.predict(observation))
    assert restored.metadata == policy.metadata
    assert checkpoint.with_suffix(".training.png").stat().st_size > 1000
    with pytest.raises(FileExistsError):
        save_policy(policy, checkpoint, history)


def test_failed_aborted_and_synthetic_data_are_not_expert_demonstrations(tmp_path: Path) -> None:
    failed = record_episode(tmp_path / "episode-failed.jsonl")
    good = record_episode(tmp_path / "episode-good.jsonl", success=True)
    with pytest.raises(ValueError, match="human demonstrations"):
        train_bc([failed, good])
    with pytest.raises(ValueError, match="two distinct"):
        train_bc([good, good], allow_synthetic=True)
    good["reason"] = "reset"
    with pytest.raises(ValueError, match="human demonstrations"):
        train_bc([good], allow_synthetic=True)


@pytest.mark.parametrize(
    "kwargs",
    [{"epochs": 0}, {"batch_size": 0}, {"validation_fraction": 1}, {"learning_rate": float("nan")}],
)
def test_invalid_training_options(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        train_bc([], **kwargs)


@pytest.mark.parametrize("invalid", [b"not a checkpoint", {"format_version": 99}])
def test_invalid_checkpoint_is_rejected(tmp_path: Path, invalid) -> None:
    path = tmp_path / "invalid.pt"
    if isinstance(invalid, bytes):
        path.write_bytes(invalid)
    else:
        torch.save(invalid, path)
    with pytest.raises(ValueError, match="checkpoint"):
        load_policy(path)


def test_successful_human_trials_train_without_synthetic_opt_in(tmp_path: Path) -> None:
    episodes = [
        record_episode(tmp_path / f"episode-{seed}.jsonl", seed=seed, success=True, approach=True)
        for seed in (1, 2)
    ]
    # The test fixture supplies human-labeled trajectories without needing a person
    # in CI. This does not create a reported human dataset or performance result.
    for episode in episodes:
        episode["header"]["controller"] = "keyboard"
    episodes.append(record_episode(tmp_path / "episode-failed.jsonl", seed=3))
    policy, _ = train_bc(episodes, epochs=1)
    assert policy.metadata["source_controllers"] == ["keyboard"]
    assert len(policy.metadata["source_episodes"]) == 2
    assert not policy.metadata["synthetic_data_allowed"]
