"""Observation types added on top of HighwayEnv's."""

from typing import Any

import numpy as np
from gymnasium import spaces
from highway_env.envs.common.observation import KinematicsGoalObservation, LidarObservation


class ProximityGoalObservation(KinematicsGoalObservation):
    """``KinematicsGoal`` with LiDAR distances to walls and parked cars appended to ``observation``.

    ``cells`` rays split the full circle in the world frame; ray ``i`` points at angle
    ``i * 2 pi / cells`` from ``+x``. Each distance is divided by ``maximum_range``, so 1 means
    nothing within range. ``achieved_goal`` and ``desired_goal`` are unchanged, so HER still works.
    """

    def __init__(self, env: Any, proximity: dict[str, float], **kwargs: Any) -> None:
        super().__init__(env, **kwargs)
        self.lidar = LidarObservation(
            env, cells=int(proximity["cells"]), maximum_range=proximity["maximum_range"]
        )

    def space(self) -> spaces.Dict:
        space = super().space()
        features, cells = len(self.features), self.lidar.cells
        low = np.concatenate([np.full(features, -np.inf), np.zeros(cells)])
        high = np.concatenate([np.full(features, np.inf), np.ones(cells)])
        space["observation"] = spaces.Box(low, high, dtype=np.float64)
        return space

    def observe(self) -> dict[str, np.ndarray]:
        observation = super().observe()
        if self.observer_vehicle:
            # Distances are negative when the car overlaps an obstacle (a crash).
            distances = np.clip(self.lidar.observe()[:, LidarObservation.DISTANCE], 0, 1)
        else:
            distances = np.ones(self.lidar.cells)
        observation["observation"] = np.concatenate([observation["observation"], distances])
        return observation
