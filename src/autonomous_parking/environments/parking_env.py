"""Parking environment for the project, built on HighwayEnv's ``ParkingEnv``."""

from typing import Any

import numpy as np
from highway_env import utils
from highway_env.envs.parking_env import ParkingEnv
from highway_env.vehicle.kinematics import Vehicle

ENV_ID = "RobustParking-v0"
START_AREA = np.array([30.0, 17.0])  # half-size [m]; any heading stays clear of the walls
START_CLEARANCE = 1.0  # m, smallest gap between a random start and any other vehicle


class RobustParkingEnv(ParkingEnv):
    """Goal-conditioned parking task with continuous acceleration and steering.

    With no config this behaves exactly like HighwayEnv's ``parking-v0``. Every
    project feature is added here as an opt-in config key whose default leaves
    that baseline unchanged, so experiments can switch features on one at a time.

    Planned extension points, all inherited from ``ParkingEnv``:

    * reward variants: ``compute_reward`` and ``_reward``
    * success and failure conditions: ``_is_success``, ``_is_terminated`` and
      ``_is_truncated``
    * randomized start poses, targets and obstacles, and curriculum stages:
      ``_create_vehicles``, ``_create_road`` and new keys in ``default_config``
    * LiDAR / proximity observations and sensor noise: the ``observation``
      config and ``define_spaces``
    * extra evaluation metrics: ``_info``

    Two rules keep runs reproducible and the algorithms comparable:

    * draw all randomness from ``self.np_random``, so that ``reset(seed=...)``
      reproduces a scenario;
    * keep the environment free of anything specific to PPO, SAC or DPO.
    """

    def __init__(
        self, config: dict[str, Any] | None = None, render_mode: str | None = None
    ) -> None:
        if config is not None:
            config = expand_feature_scales(config)
        # AbstractEnv.__init__ calls reset(), so any attribute that _reset()
        # relies on must be set before this call.
        super().__init__(config=config, render_mode=render_mode)

    def _create_vehicles(self) -> None:
        # Opt-in keys are read with .get so that the default config stays equal to parking-v0's.
        count_range = self.config.get("vehicles_count_range")
        if count_range is None:
            super()._create_vehicles()
        else:
            # The parent reads vehicles_count, so set it to this episode's draw for the call.
            count = self.config["vehicles_count"]
            low, high = count_range
            self.config["vehicles_count"] = int(self.np_random.integers(low, high + 1))
            try:
                super()._create_vehicles()
            finally:
                self.config["vehicles_count"] = count
        if self.config.get("random_start", False):
            for vehicle in self.controlled_vehicles:
                self._place_at_random_start(vehicle)

    def _place_at_random_start(self, vehicle: Vehicle) -> None:
        """Move the car to a random position in the lot, clear of other vehicles and its goal."""
        others = [other for other in self.road.vehicles if other is not vehicle]
        while True:
            vehicle.position = self.np_random.uniform(-START_AREA, START_AREA)
            near_goal = np.linalg.norm(vehicle.position - vehicle.goal.position) < vehicle.LENGTH
            blocked = any(overlaps(vehicle, other, START_CLEARANCE) for other in others)
            if not near_goal and not blocked:
                break
        vehicle.on_state_update()


def overlaps(first: Vehicle, second: Vehicle, margin: float = 0.0) -> bool:
    """Whether ``first`` intersects ``second`` enlarged by ``margin`` on every side."""
    half = np.array([second.LENGTH, second.WIDTH]) / 2 + margin
    corners = half * np.array([[-1, -1], [-1, 1], [1, 1], [1, -1], [-1, -1]])
    c, s = np.cos(second.heading), np.sin(second.heading)
    enlarged = corners @ np.array([[c, s], [-s, c]]) + second.position
    still = np.zeros(2)
    return utils.are_polygons_intersecting(first.polygon(), enlarged, still, still)[0]


def expand_feature_scales(config: dict[str, Any]) -> dict[str, Any]:
    """Turn ``observation.features`` given as ``{feature: scale}`` into HighwayEnv's lists.

    HighwayEnv expects two parallel lists, ``features`` and ``scales``. Our config
    keeps each scale next to its feature instead, so the two cannot get out of
    step. A config that already uses the lists is returned unchanged.
    """
    observation = config.get("observation")
    if not isinstance(observation, dict) or not isinstance(observation.get("features"), dict):
        return config
    if "scales" in observation:
        raise ValueError("observation.features already gives the scales; remove observation.scales")
    features = observation["features"]
    expanded = {**observation, "features": list(features), "scales": list(features.values())}
    return {**config, "observation": expanded}
