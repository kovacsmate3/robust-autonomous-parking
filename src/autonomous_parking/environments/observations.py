"""Observation types added on top of HighwayEnv's."""

from typing import Any

import numpy as np
from gymnasium import spaces
from highway_env.envs.common.observation import KinematicsGoalObservation, LidarObservation


class ProximityGoalObservation(KinematicsGoalObservation):
    """``KinematicsGoal`` with LiDAR distances to obstacles appended to ``observation``.

    ``cells`` rays split the full circle in the world frame; ray ``i`` points at angle
    ``i * 2 pi / cells`` from ``+x``. Each distance is divided by ``maximum_range``, so 1 means
    nothing within range. With ``ego_frame`` the angles are measured from the car's heading
    instead and the distances from the car's outline instead of its centre.
    ``achieved_goal`` and ``desired_goal`` are unchanged, so HER still works.
    """

    def __init__(self, env: Any, proximity: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(env, **kwargs)
        self.cells = int(proximity["cells"])
        self.maximum_range = float(proximity["maximum_range"])
        self.ego_frame = bool(proximity.get("ego_frame", False))
        self.lidar = LidarObservation(env, cells=self.cells, maximum_range=self.maximum_range)

    def space(self) -> spaces.Dict:
        space = super().space()
        features = len(self.features)
        low = np.concatenate([np.full(features, -np.inf), np.zeros(self.cells)])
        high = np.concatenate([np.full(features, np.inf), np.ones(self.cells)])
        space["observation"] = spaces.Box(low, high, dtype=np.float64)
        return space

    def observe(self) -> dict[str, np.ndarray]:
        observation = super().observe()
        if not self.observer_vehicle:
            distances = np.ones(self.cells)
        elif self.ego_frame:
            distances = self.ego_distances() / self.maximum_range
        else:
            # Distances are negative when the car overlaps an obstacle (a crash).
            distances = np.clip(self.lidar.observe()[:, LidarObservation.DISTANCE], 0, 1)
        observation["observation"] = np.concatenate([observation["observation"], distances])
        return observation

    def ego_distances(self) -> np.ndarray:
        """Free space in metres from the car's outline along rays that turn with the car.

        Unlike ``LidarObservation``, this sees an obstacle whose centre is out of range, such as
        a long wall, so ``maximum_range`` can be short.
        """
        car = self.observer_vehicle
        relative = np.arange(self.cells) * 2 * np.pi / self.cells
        angles = car.heading + relative
        directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        obstacles = [
            o for o in self.env.road.vehicles + self.env.road.objects if o is not car and o.solid
        ]
        if not obstacles:
            return np.full(self.cells, self.maximum_range)
        hits = ray_box_distances(
            car.position,
            directions,
            np.array([o.position for o in obstacles]),
            np.array([o.heading for o in obstacles]),
            np.array([[o.LENGTH / 2, o.WIDTH / 2] for o in obstacles]),
        ).min(axis=0)
        with np.errstate(divide="ignore"):
            outline = np.minimum(
                car.LENGTH / 2 / np.abs(np.cos(relative)), car.WIDTH / 2 / np.abs(np.sin(relative))
            )
        return np.clip(hits - outline, 0, self.maximum_range)


def ray_box_distances(
    origin: np.ndarray,
    directions: np.ndarray,
    centres: np.ndarray,
    headings: np.ndarray,
    half_sizes: np.ndarray,
) -> np.ndarray:
    """Distance from ``origin`` along each unit direction to each rotated box, shape (boxes, rays).

    Inf where a ray misses, 0 where ``origin`` is inside the box. Slab test in each box's frame.
    """
    c, s = np.cos(headings)[:, None], np.sin(headings)[:, None]
    offset = origin - centres
    start = np.stack(
        [c * offset[:, :1] + s * offset[:, 1:], c * offset[:, 1:] - s * offset[:, :1]], -1
    )
    dx, dy = directions[:, 0], directions[:, 1]
    direction = np.stack([c * dx + s * dy, c * dy - s * dx], -1)
    direction = np.where(direction == 0, 1e-12, direction)
    half = half_sizes[:, None, :]
    first, second = (-half - start) / direction, (half - start) / direction
    near = np.minimum(first, second).max(axis=-1)
    far = np.maximum(first, second).min(axis=-1)
    near = np.maximum(near, 0)
    return np.where(far >= near, near, np.inf)
