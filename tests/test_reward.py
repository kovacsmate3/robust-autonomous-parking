"""Tests for compute_reward, which HER uses to relabel transitions (#15)."""

from pathlib import Path

import numpy as np
import pytest

from autonomous_parking.environments import RobustParkingEnv
from autonomous_parking.utils.config import load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "environment.yaml"
FULL_THROTTLE = np.array([1.0, 0.0], dtype=np.float32)


def drive_into_a_wall(environment: RobustParkingEnv) -> list[tuple[dict, float, dict]]:
    """Step at full throttle until the episode ends; return (observation, reward, info) per step."""
    environment.reset(seed=0)
    steps = []
    for _ in range(100):
        observation, reward, terminated, truncated, info = environment.step(FULL_THROTTLE)
        steps.append((observation, reward, info))
        if terminated or truncated:
            break
    assert steps[-1][2]["crashed"]
    return steps


@pytest.mark.parametrize("variant", [{}, {"success_reward": 5}, {"reward_heading_weight": 0.1}])
def test_compute_reward_matches_the_step_reward_including_the_crash(variant: dict) -> None:
    environment = RobustParkingEnv(load_config(CONFIG_PATH) | variant)
    try:
        for observation, reward, info in drive_into_a_wall(environment):
            goals = observation["achieved_goal"], observation["desired_goal"]
            assert environment.compute_reward(*goals, info) == reward
    finally:
        environment.close()


def test_compute_reward_on_a_batch_adds_the_penalty_per_row() -> None:
    environment = RobustParkingEnv(load_config(CONFIG_PATH))
    try:
        steps = drive_into_a_wall(environment)
        achieved = np.stack([observation["achieved_goal"] for observation, _, _ in steps])
        desired = np.stack([observation["desired_goal"] for observation, _, _ in steps])
        infos = np.array([info for *_, info in steps])  # HER passes an object array of dicts

        rewards = environment.compute_reward(achieved, desired, infos)

        np.testing.assert_allclose(rewards, [reward for _, reward, _ in steps])
    finally:
        environment.close()


def test_compute_reward_ignores_crashes_by_default() -> None:
    environment = RobustParkingEnv()
    try:
        observation, *_, info = drive_into_a_wall(environment)[-1]
        goals = observation["achieved_goal"], observation["desired_goal"]
        assert environment.compute_reward(*goals, info) == environment.compute_reward(*goals, {})
    finally:
        environment.close()


def test_success_reward_is_paid_only_on_success() -> None:
    config = load_config(CONFIG_PATH)
    environment = RobustParkingEnv(config | {"success_reward": 5})
    baseline = RobustParkingEnv(config)
    try:
        observation, _ = environment.reset(seed=0)
        desired = observation["desired_goal"]
        achieved = np.stack([observation["achieved_goal"], desired])  # at the start, on the goal
        targets, infos = np.stack([desired] * 2), [{}] * 2

        rewards = environment.compute_reward(achieved, targets, infos)

        expected = baseline.compute_reward(achieved, targets, infos) + np.array([0, 5])
        np.testing.assert_allclose(rewards, expected)
        assert [environment._is_success(a, desired) for a in achieved] == [False, True]
    finally:
        environment.close()
        baseline.close()


def test_reward_success_bonus_is_a_deprecated_alias_of_success_reward() -> None:
    config = load_config(CONFIG_PATH)
    with pytest.warns(FutureWarning, match="success_reward"):
        alias = RobustParkingEnv(config | {"reward_success_bonus": 5})
    environment = RobustParkingEnv(config | {"success_reward": 5})
    try:
        observation, _ = alias.reset(seed=0)
        desired = observation["desired_goal"]
        achieved = np.stack([observation["achieved_goal"], desired])
        targets, infos = np.stack([desired] * 2), [{}] * 2
        np.testing.assert_allclose(
            alias.compute_reward(achieved, targets, infos),
            environment.compute_reward(achieved, targets, infos),
        )
        assert alias.config["success_reward"] == 5
    finally:
        alias.close()
        environment.close()


def test_heading_weight_changes_the_reward_but_not_success() -> None:
    config = load_config(CONFIG_PATH)
    environment = RobustParkingEnv(config | {"reward_heading_weight": 0.1})
    baseline = RobustParkingEnv(config)
    desired = np.array([0.1, 0.14, 0, 0, 0, 1])  # a spot facing up
    heading = np.radians(70)  # 20 degrees off, on the spot centre
    achieved = np.array([0.1, 0.14, 0, 0, np.cos(heading), np.sin(heading)])
    try:
        assert environment.compute_reward(achieved, desired, {}) < -0.12
        assert baseline.compute_reward(achieved, desired, {}) > -0.12
        assert environment._is_success(achieved, desired)
    finally:
        environment.close()
        baseline.close()
