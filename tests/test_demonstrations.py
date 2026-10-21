"""Real-simulator regressions for the opt-in demonstration task."""

import numpy as np
import pytest

from autonomous_parking.environments.demonstration_env import DemonstrationParkingEnv


def test_collection_spaces_seed_and_obstacles() -> None:
    env = DemonstrationParkingEnv({"vehicles_count": 10})
    try:
        first, _ = env.reset(seed=42)
        second, _ = env.reset(seed=42)
        assert first in env.observation_space
        proximity = first["observation"][6:]
        assert proximity.shape == (16,)
        assert np.any(proximity < 1)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        observation, *_ = env.step(np.array([0.3, -0.2], dtype=np.float32))
        assert observation in env.observation_space
    finally:
        env.close()


def test_success_requires_stopping_containment_alignment_and_hold() -> None:
    env = DemonstrationParkingEnv({"collection_start": [0, 0, 0]})
    try:
        env.reset(seed=42)
        for _ in range(4):
            _, _, terminated, _, info = env.step(np.zeros(2, dtype=np.float32))
            assert not terminated
            assert not info["is_success"]
        _, _, terminated, _, info = env.step(np.zeros(2, dtype=np.float32))
        assert terminated and info["is_success"]
        assert info["contained"]
        env.reset(seed=42)
        assert env.parked_seconds == 0
        env.vehicle.speed = 10
        assert not env.parking_pose_is_valid()
        env.vehicle.speed = 0
        env.vehicle.heading += np.pi
        assert not env.parking_pose_is_valid()
        env.vehicle.heading -= np.pi
        env.vehicle.position[0] += 1.5
        assert not env.parking_pose_is_valid()
    finally:
        env.close()


def test_heading_wraparound_and_collision_precedence() -> None:
    env = DemonstrationParkingEnv({"collection_start": [0, 0, 360]})
    try:
        env.reset(seed=1)
        assert env.parking_pose_is_valid()
        env.vehicle.crashed = True
        _, _, terminated, _, info = env.step(np.zeros(2, dtype=np.float32))
        assert terminated and info["crashed"] and not info["is_success"]
    finally:
        env.close()


@pytest.mark.parametrize(
    "config",
    [
        {"manual_control": True},
        {"vehicles_count": -1},
        {"controlled_vehicles": 2},
        {"duration": 0},
        {"simulation_frequency": 14},
        {"collection": {"proximity_cells": 16}},
        {"observation": {"type": "Kinematics"}},
        {"collection": {"hold_seconds": float("nan")}},
        {"collection_start": [0, 0]},
    ],
)
def test_invalid_collection_config_is_rejected(config: dict) -> None:
    with pytest.raises(ValueError):
        DemonstrationParkingEnv(config)
