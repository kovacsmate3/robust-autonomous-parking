"""Tests for the opt-in success tolerances of RobustParkingEnv (#10)."""

import gymnasium as gym
import numpy as np
import pytest

from autonomous_parking.environments import RobustParkingEnv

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
