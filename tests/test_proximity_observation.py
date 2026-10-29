"""Tests for the opt-in proximity (LiDAR) observation."""

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from highway_env.vehicle.kinematics import Vehicle

from autonomous_parking.environments import RobustParkingEnv

CELLS, RANGE = 16, 60.0
BASE_OBSERVATION = {
    "type": "KinematicsGoal",
    "features": ["x", "y", "vx", "vy", "cos_h", "sin_h"],
    "scales": [100, 100, 5, 5, 1, 1],
    "normalize": False,
}
PROXIMITY_OBSERVATION = {
    **BASE_OBSERVATION,
    "proximity": {"cells": CELLS, "maximum_range": RANGE},
}


def make_env(**config: Any) -> RobustParkingEnv:
    return RobustParkingEnv({"observation": PROXIMITY_OBSERVATION, **config})


@pytest.fixture
def env() -> Iterator[RobustParkingEnv]:
    environment = make_env()
    yield environment
    environment.close()


def rays(env: RobustParkingEnv) -> np.ndarray:
    return env.observation_type.observe()["observation"][6:]


def test_observations_lie_in_declared_space() -> None:
    environment = make_env(vehicles_count=10)
    try:
        observation, _ = environment.reset(seed=0)
        environment.action_space.seed(0)
        space = environment.observation_space
        assert space["observation"].shape == (6 + CELLS,)
        assert space["achieved_goal"].shape == space["desired_goal"].shape == (6,)
        for _ in range(50):
            assert observation in space
            np.testing.assert_array_equal(
                observation["observation"][:6], observation["achieved_goal"]
            )
            observation, _, terminated, truncated, _ = environment.step(
                environment.action_space.sample()
            )
            if terminated or truncated:
                break
        assert observation in space
    finally:
        environment.close()


def test_walls_are_observed(env: RobustParkingEnv) -> None:
    env.reset(seed=0)  # the car starts at (0, 0); walls are 1 m thick at x = +-35, y = +-21

    distances = rays(env) * RANGE

    assert distances[0] == pytest.approx(34.5)  # ray 0 points along +x
    assert distances[CELLS // 4] == pytest.approx(20.5)  # +y
    assert np.all(distances < RANGE)


def test_parked_vehicle_in_front_shortens_matching_ray(env: RobustParkingEnv) -> None:
    env.reset(seed=0)
    env.vehicle.heading = 0.0
    before = rays(env)

    env.road.vehicles.append(Vehicle(env.road, [10.0, 0.0]))  # 5 m long: rear at x = 7.5
    after = rays(env)

    assert after[0] * RANGE == pytest.approx(7.5)
    np.testing.assert_array_equal(after[1:], before[1:])


def test_proximity_leaves_rewards_and_goals_unchanged() -> None:
    baseline = RobustParkingEnv({"observation": BASE_OBSERVATION, "vehicles_count": 10})
    environment = make_env(vehicles_count=10)
    try:
        first, _ = environment.reset(seed=3)
        expected, _ = baseline.reset(seed=3)
        actions = np.random.default_rng(0).uniform(-1, 1, size=(20, 2)).astype(np.float32)
        for action in actions:
            for key in ("achieved_goal", "desired_goal"):
                np.testing.assert_array_equal(first[key], expected[key])
            first, reward, *_ = environment.step(action)
            expected, expected_reward, *_ = baseline.step(action)
            assert reward == expected_reward
    finally:
        baseline.close()
        environment.close()


def make_ego_env(maximum_range: float = RANGE) -> RobustParkingEnv:
    proximity = {"cells": CELLS, "maximum_range": maximum_range, "ego_frame": True}
    return RobustParkingEnv({"observation": {**BASE_OBSERVATION, "proximity": proximity}})


def test_ego_frame_rays_turn_with_the_car_and_start_at_its_outline() -> None:
    environment = make_ego_env()
    try:
        environment.reset(seed=0)
        environment.vehicle.heading = 0.0
        environment.road.vehicles.append(Vehicle(environment.road, [10.0, 0.0]))
        # Rear of the parked car at x = 7.5, front of ours at x = 2.5.
        assert rays(environment)[0] * RANGE == pytest.approx(5.0)

        environment.vehicle.heading = np.pi / 2  # ray 0 now points along +y, ray 4 along -x
        distances = rays(environment) * RANGE
        assert distances[0] == pytest.approx(20.5 - 2.5)  # wall face at y = 20.5
        assert distances[CELLS // 4] == pytest.approx(34.5 - 1.0)  # half the car's width is 1 m
    finally:
        environment.close()


def test_ego_frame_sees_a_wall_whose_centre_is_out_of_range() -> None:
    environment = make_ego_env(maximum_range=20)
    try:
        environment.reset(seed=0)
        environment.vehicle.position = np.array([22.0, 18.0])
        assert rays(environment).min() < 1
    finally:
        environment.close()
