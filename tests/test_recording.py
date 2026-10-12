"""Persistence, safety and replay tests using real parking transitions."""

import json
from pathlib import Path

import numpy as np
import pytest

from autonomous_parking.data.demonstrations import (
    EpisodeWriter,
    export_transitions,
    load_episode,
    load_episodes,
    replay_episode,
)
from autonomous_parking.environments.demonstration_env import DemonstrationParkingEnv


def record_episode(
    path: Path, seed: int = 42, success: bool = False, approach: bool = False
) -> dict:
    config = {"collection_start": [-0.4 if approach else 0, 0, 0]} if success else {"duration": 0.4}
    env = DemonstrationParkingEnv(config)
    try:
        observation, _ = env.reset(seed=seed)
        writer = EpisodeWriter(
            path,
            env,
            observation,
            {
                "seed": seed,
                "controller": "scripted",
                "participant": "test",
                "scenario_id": f"easy-{seed}",
                "level": "easy",
            },
        )
        for index in range(7 if approach else 5):
            acceleration = (0.3 if index == 0 else -0.3) if approach and index < 2 else 0
            action = np.array([acceleration, 0], dtype=np.float32)
            result = env.step(action)
            writer.record(action, result)
            if result[2] or result[3]:
                break
        writer.finish()
    finally:
        env.close()
    return load_episode(path)


@pytest.mark.parametrize("success", [False, True])
def test_replay_and_pickle_free_export(tmp_path: Path, success: bool) -> None:
    episode = record_episode(tmp_path / "episode-000.jsonl", success=success)
    assert episode["reason"] == ("success" if success else "timeout")
    assert replay_episode(episode) == len(episode["steps"])
    output = tmp_path / "transitions.npz"
    export_transitions([episode], output)
    with np.load(output, allow_pickle=False) as arrays:
        assert arrays["observations"].shape[1] == 34
        assert arrays["actions"].shape == (len(episode["steps"]), 2)
        assert arrays["outcomes"][0] == episode["reason"]
        assert bool(arrays["episode_complete"].all())
        assert json.loads(str(arrays["metadata"]))["schema_version"] == 1
    with pytest.raises(FileExistsError):
        export_transitions([episode], output)
    assert len(load_episodes([tmp_path, tmp_path / "episode-000.jsonl"])) == 1


def test_interruption_recovers_only_complete_transitions(tmp_path: Path) -> None:
    path = tmp_path / "episode-000.jsonl"
    original = record_episode(path)
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + '\n{"kind": "step",', encoding="utf-8")
    episode = load_episode(path)
    assert episode["reason"] == "interrupted" and not episode["complete"]
    assert len(episode["steps"]) == len(original["steps"])


def test_wrong_action_and_false_success_are_rejected(tmp_path: Path) -> None:
    env = DemonstrationParkingEnv()
    try:
        observation, _ = env.reset(seed=0)
        writer = EpisodeWriter(
            tmp_path / "episode-000.jsonl",
            env,
            observation,
            {
                "seed": 0,
                "controller": "scripted",
                "participant": "test",
                "scenario_id": "test",
                "level": "easy",
            },
        )
        result = env.step(np.array([0.4, 0], dtype=np.float32))
        with pytest.raises(ValueError, match="applied control"):
            writer.record(np.zeros(2, dtype=np.float32), result)
        with pytest.raises(ValueError, match="nonterminal"):
            writer.finish("success")
        writer.finish("reset")
        assert load_episode(writer.path)["reason"] == "reset"
    finally:
        env.close()


@pytest.mark.parametrize(
    "mutation",
    ["action", "chain", "outcome", "footer", "schema", "header", "non_mapping", "nonfinite"],
)
def test_corrupt_episode_is_rejected(tmp_path: Path, mutation: str) -> None:
    path = tmp_path / "episode-000.jsonl"
    record_episode(path)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if mutation == "action":
        records[1]["action"] = [2, 0]
    elif mutation == "chain":
        records[1]["observation"]["observation"][0] += 1
    elif mutation == "outcome":
        records[-1]["reason"] = "success"
    elif mutation == "footer":
        records.append(records[-1])
    elif mutation == "schema":
        records[0]["schema_version"] = 99
    elif mutation == "header":
        records[0].pop("seed")
    elif mutation == "non_mapping":
        records[1] = []
    else:
        records[1]["pose"][0] = float("nan")
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_episode(path)


def test_replay_detects_tampering(tmp_path: Path) -> None:
    episode = record_episode(tmp_path / "episode-000.jsonl")
    episode["steps"][0]["next_observation"]["observation"][0] += 1
    with pytest.raises(AssertionError):
        replay_episode(episode)
