"""Tests for compute_reward, which HER uses to relabel transitions (#15)."""

from pathlib import Path

import numpy as np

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


def test_compute_reward_matches_the_step_reward_including_the_crash() -> None:
    environment = RobustParkingEnv(load_config(CONFIG_PATH))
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
