"""Simulation environments. Importing this package registers them with Gymnasium."""

import gymnasium as gym

from autonomous_parking.environments.parking_env import ENV_ID, RobustParkingEnv

gym.register(
    id=ENV_ID,
    entry_point="autonomous_parking.environments.parking_env:RobustParkingEnv",
)

__all__ = ["ENV_ID", "RobustParkingEnv"]
