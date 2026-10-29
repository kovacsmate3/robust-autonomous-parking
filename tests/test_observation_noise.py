"""Tests for the opt-in sensor noise on the observation (#19)."""

from typing import Any

import numpy as np

from autonomous_parking.environments import RobustParkingEnv

NOISE = 0.05
PROXIMITY_OBSERVATION = {
    "type": "KinematicsGoal",
    "features": ["x", "y", "vx", "vy", "cos_h", "sin_h"],
    "scales": [100, 100, 5, 5, 1, 1],
    "normalize": False,
    "proximity": {"cells": 16, "maximum_range": 60},
}


def actions(count: int = 20) -> np.ndarray:
    return np.random.default_rng(0).uniform(-1.0, 1.0, size=(count, 2)).astype(np.float32)


def rollout(config: dict[str, Any], seed: int = 42) -> list[tuple]:
    """Reset with ``seed``, step through ``actions()`` and end with an unseeded reset."""
    environment = RobustParkingEnv(config)
    try:
        steps = [(environment.reset(seed=seed)[0],)]
        for action in actions():
            observation, reward, terminated, truncated, info = environment.step(action)
            steps.append((observation, reward, terminated, truncated, info["is_success"]))
            if terminated or truncated:
                break
        steps.append((environment.reset()[0],))
        return steps
    finally:
        environment.close()


def assert_same_steps(first: list[tuple], second: list[tuple]) -> None:
    assert len(first) == len(second)
    for (observation, *rest), (expected, *expected_rest) in zip(first, second, strict=True):
        assert observation.keys() == expected.keys()
        for key in observation:
            np.testing.assert_array_equal(observation[key], expected[key])
        assert rest == expected_rest


def test_zero_noise_leaves_the_environment_unchanged() -> None:
    assert "observation_noise" not in RobustParkingEnv().config
    # Includes the unseeded reset at the end, so zero noise draws nothing from np_random.
    assert_same_steps(rollout({"observation_noise": 0}), rollout({}))


def test_same_seed_reproduces_the_noisy_observations() -> None:
    config = {"observation_noise": NOISE, "observation": PROXIMITY_OBSERVATION}
    assert_same_steps(rollout(config), rollout(config))


def test_noise_changes_the_observation_but_not_reward_success_or_goal() -> None:
    noisy, exact = RobustParkingEnv({"observation_noise": NOISE}), RobustParkingEnv()
    try:
        observation, _ = noisy.reset(seed=3)
        expected, _ = exact.reset(seed=3)
        for action in actions():
            assert not np.array_equal(observation["achieved_goal"], expected["achieved_goal"])
            np.testing.assert_array_equal(observation["observation"], observation["achieved_goal"])
            np.testing.assert_array_equal(observation["desired_goal"], expected["desired_goal"])
            observation, *result, info = noisy.step(action)
            expected, *expected_result, expected_info = exact.step(action)
            assert result == expected_result  # reward, terminated, truncated
            assert info["is_success"] == expected_info["is_success"]
            assert info["crashed"] == expected_info["crashed"]
            np.testing.assert_array_equal(noisy.vehicle.position, exact.vehicle.position)
            if info["crashed"]:
                break

        # A car standing on its goal is parked, however noisy its reading.
        for environment in (noisy, exact):
            environment.reset(seed=3)
            vehicle = environment.vehicle
            vehicle.position, vehicle.heading = vehicle.goal.position.copy(), vehicle.goal.heading
            vehicle.speed = 0.0
        _, reward, terminated, _, info = noisy.step(np.zeros(2, dtype=np.float32))
        _, expected_reward, *_ = exact.step(np.zeros(2, dtype=np.float32))
        assert terminated and info["is_success"]
        assert reward == expected_reward
    finally:
        noisy.close()
        exact.close()


def test_noisy_proximity_distances_stay_in_the_observation_space() -> None:
    config = {"observation": PROXIMITY_OBSERVATION, "vehicles_count": 10}
    environment = RobustParkingEnv({**config, "observation_noise": NOISE})
    try:
        observation, _ = environment.reset(seed=0)
        for action in actions():
            assert observation in environment.observation_space
            exact_rays = environment.observation_type.observe()["observation"][6:]
            assert not np.array_equal(observation["observation"][6:], exact_rays)
            observation, _, terminated, truncated, _ = environment.step(action)
            if terminated or truncated:
                break
    finally:
        environment.close()
