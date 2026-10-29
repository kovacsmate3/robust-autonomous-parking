"""Tests for the opt-in success tolerances of RobustParkingEnv (#10)."""

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from autonomous_parking.environments import RobustParkingEnv
from autonomous_parking.utils.config import load_config

STRICT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "environment_strict.yaml"
SCALES = np.array([100, 100, 5, 5, 1, 1])
GOAL = np.array([0, 0, 0, 0, 1, 0]) / SCALES  # spot centre, heading 0, at rest


def pose(x: float = 0, heading_degrees: float = 0, speed: float = 0) -> np.ndarray:
    heading = np.radians(heading_degrees)
    return np.array([x, 0, speed, 0, np.cos(heading), np.sin(heading)]) / SCALES


TOLERANCES = [
    ("success_position_tolerance", 0.5, lambda value: pose(x=value)),
    ("success_heading_tolerance_degrees", 10.0, lambda value: pose(heading_degrees=value)),
    ("success_speed_tolerance", 0.5, lambda value: pose(speed=value)),
]


@pytest.mark.parametrize(("key", "tolerance", "make_pose"), TOLERANCES)
@pytest.mark.parametrize(("factor", "expected"), [(1 - 1e-6, True), (1, True), (1 + 1e-6, False)])
def test_success_at_each_tolerance(key, tolerance, make_pose, factor, expected) -> None:
    environment = RobustParkingEnv({key: tolerance})
    try:
        assert environment._is_success(make_pose(tolerance * factor), GOAL) == expected
    finally:
        environment.close()


@pytest.mark.parametrize("make_pose", [lambda: pose(x=5), lambda: pose(heading_degrees=50)])
def test_loose_tolerances_keep_the_baseline_limits(make_pose) -> None:
    environment = RobustParkingEnv(
        {
            "success_position_tolerance": 1000.0,
            "success_heading_tolerance_degrees": 180.0,
            "success_speed_tolerance": 1000.0,
        }
    )
    try:
        assert not environment._is_success(make_pose(), GOAL)
    finally:
        environment.close()


def test_no_tolerances_keep_the_baseline_success() -> None:
    environment = RobustParkingEnv()
    baseline = gym.make("parking-v0").unwrapped
    try:
        for achieved in [pose(x=1.4), pose(x=1.5), pose(heading_degrees=33), pose(speed=10)]:
            assert environment._is_success(achieved, GOAL) == baseline._is_success(achieved, GOAL)
    finally:
        environment.close()
        baseline.close()


@pytest.mark.parametrize(
    ("config", "parked"), [({}, True), ({"success_speed_tolerance": 0.5}, False)]
)
def test_info_and_termination_follow_the_success_check(config, parked) -> None:
    environment = RobustParkingEnv(config)
    try:
        environment.reset(seed=0)
        vehicle = environment.vehicle
        vehicle.position, vehicle.heading = vehicle.goal.position, vehicle.goal.heading
        vehicle.speed = 3.0  # on the spot, but still moving
        observation = environment.observation_type.observe()

        info = environment._info(observation, np.zeros(2))

        assert info["is_success"] == parked
        assert not info["crashed"]
        assert environment._is_terminated() == parked
    finally:
        environment.close()


@pytest.mark.parametrize(("speed", "parked"), [(3.0, False), (0.0, True)])
def test_strict_scene_counts_the_car_as_parked_once_it_stops(speed, parked) -> None:
    environment = RobustParkingEnv(load_config(STRICT_CONFIG))
    try:
        environment.reset(seed=0)
        vehicle = environment.vehicle
        vehicle.position, vehicle.heading = vehicle.goal.position, vehicle.goal.heading
        vehicle.speed = speed
        observation = environment.observation_type.observe()

        info = environment._info(observation, np.zeros(2))

        assert info["is_success"] == parked
        assert environment._is_terminated() == parked
    finally:
        environment.close()


def test_backed_in_counts_only_with_reverse_parking() -> None:
    backed_in = pose(heading_degrees=180)
    default, reverse = RobustParkingEnv(), RobustParkingEnv({"reverse_parking": True})
    try:
        assert not default._is_success(backed_in, GOAL)
        assert reverse._is_success(backed_in, GOAL)
        assert reverse.compute_reward(backed_in, GOAL, {}) == pytest.approx(0, abs=1e-6)
        tolerant = RobustParkingEnv(
            {"reverse_parking": True, "success_heading_tolerance_degrees": 5}
        )
        assert tolerant._is_success(pose(heading_degrees=176), GOAL)
        assert not tolerant._is_success(pose(heading_degrees=174), GOAL)
        tolerant.close()
    finally:
        default.close()
        reverse.close()


def test_success_reward_is_added_on_parked_rows_only() -> None:
    environment = RobustParkingEnv({"success_reward": 2, "success_speed_tolerance": 0.5})
    baseline = RobustParkingEnv()
    try:
        achieved = np.stack([pose(), pose(x=5), pose(speed=1)])
        desired = np.stack([GOAL] * 3)
        bonus = environment.compute_reward(achieved, desired, [{}] * 3)
        expected = baseline.compute_reward(achieved, desired, [{}] * 3)
        np.testing.assert_allclose(bonus - expected, [2, 0, 0])
    finally:
        environment.close()
        baseline.close()


def test_step_reward_includes_the_success_reward() -> None:
    environment = RobustParkingEnv({"success_reward": 2})
    try:
        environment.reset(seed=0)
        vehicle = environment.vehicle
        vehicle.position = vehicle.goal.position.copy()
        vehicle.heading = vehicle.goal.heading
        assert environment._reward(np.zeros(2)) == pytest.approx(2, abs=0.01)
    finally:
        environment.close()
