"""Known geometry, explicit abort denominators and matched-scenario reporting."""

import csv
from pathlib import Path

import numpy as np
from test_recording import record_episode

from autonomous_parking.evaluation.human_baseline import (
    aggregate_metrics,
    episode_metrics,
    matched_metrics,
    save_report,
)


def test_known_metrics_and_report(tmp_path: Path) -> None:
    episode = record_episode(tmp_path / "episode-000.jsonl", success=True)
    row = episode_metrics(episode)
    assert row["path_length_m"] == 0
    assert row["position_error_m"] == 0
    assert row["simulated_seconds"] == 1
    assert row["outcome"] == "success"
    report = tmp_path / "report"
    summary = save_report([episode], report)
    assert summary[0]["success_rate"] == 1
    assert summary[0]["collision_rate"] == 0
    assert (report / "trajectories.png").stat().st_size > 1000
    assert (report / "baseline_comparison.png").stat().st_size > 1000
    with (report / "episodes.csv").open() as file:
        assert len(list(csv.DictReader(file))) == 1


def test_geometry_is_measured_in_meters_and_wrapped_degrees(tmp_path: Path) -> None:
    episode = record_episode(tmp_path / "episode-000.jsonl", success=True)
    goal = episode["header"]["goal"]
    episode["header"]["pose"] = [goal[0], goal[1], goal[2], 0]
    episode["steps"] = [{"pose": [goal[0] + 3, goal[1] + 4, goal[2] + 2 * np.pi, 0], "reward": -1}]
    row = episode_metrics(episode)
    assert row["path_length_m"] == 5
    assert row["position_error_m"] == 5
    assert row["heading_error_degrees"] < 1e-10


def test_abort_accounting_and_scenario_matching(tmp_path: Path) -> None:
    episode = record_episode(tmp_path / "episode-000.jsonl", success=True)
    first = episode_metrics(episode)
    aborted = {**first, "outcome": "reset", "scenario_hash": "other"}
    second = {**first, "participant": "agent", "controller": "bc"}
    rows = [first, aborted, second]
    summary = aggregate_metrics(rows)
    human = next(s for s in summary if s["participant"] == "test")
    assert human["success_rate"] == 1
    assert human["success_per_attempt"] == 0.5
    assert human["aborted_or_interrupted"] == 1
    matched = matched_metrics(rows)
    assert all(s["attempts"] == 1 for s in matched)
    assert len(matched) == 2
