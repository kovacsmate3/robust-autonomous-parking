"""Parking environment for the project, built on HighwayEnv's ``ParkingEnv``."""

from typing import Any

import numpy as np
from highway_env import utils
from highway_env.envs.parking_env import ParkingEnv
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.objects import Obstacle, RoadObject

from autonomous_parking.environments.observations import ProximityGoalObservation

ENV_ID = "RobustParking-v0"
START_AREA = np.array([30.0, 17.0])  # half-size [m]; any heading stays clear of the walls
START_CLEARANCE = 1.0  # m, smallest gap between a random start and any other vehicle
GOAL_CORRIDOR_HALF_WIDTH = 4.0  # m, trees stay out of this strip from the goal to the aisle centre

type Observation = dict[str, np.ndarray]


class Tree(Obstacle):
    """A 2 m by 2 m static obstacle standing anywhere in the lot."""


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
    * LiDAR / proximity observations: the ``observation`` config and
      ``define_spaces``
    * sensor noise on what the policy sees: ``reset`` and ``step``
    * extra evaluation metrics: ``_info``

    Two rules keep runs reproducible and the algorithms comparable:

    * draw all randomness from ``self.np_random``, so that ``reset(seed=...)``
      reproduces a scenario;
    * keep the environment free of anything specific to PPO, SAC or DDPG.
    """

    def __init__(
        self, config: dict[str, Any] | None = None, render_mode: str | None = None
    ) -> None:
        if config is not None:
            config = expand_feature_scales(config)
        # AbstractEnv.__init__ calls reset(), so any attribute that _reset()
        # relies on must be set before this call.
        super().__init__(config=config, render_mode=render_mode)

    def define_spaces(self) -> None:
        super().define_spaces()
        observation = self.config["observation"]
        if "proximity" in observation:
            if observation["type"] != "KinematicsGoal":
                raise ValueError("observation.proximity requires observation.type KinematicsGoal")
            self.observation_type = ProximityGoalObservation(self, **observation)
            self.observation_space = self.observation_type.space()

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[Observation, dict]:
        observation, info = super().reset(seed=seed, options=options)
        return self._add_observation_noise(observation), info

    def step(self, action: np.ndarray) -> tuple[Observation, float, bool, bool, dict]:
        observation, reward, terminated, truncated, info = super().step(action)
        return self._add_observation_noise(observation), reward, terminated, truncated, info

    def _add_observation_noise(self, observation: Observation) -> Observation:
        """Gaussian noise with standard deviation ``observation_noise`` on the car's own state.

        The standard deviation is a fraction of each feature's scale. ``observation`` and
        ``achieved_goal`` get the same draw, since they are one reading of the car's state; each
        LiDAR distance gets its own and stays in [0, 1]. The goal stays exact. Reward and success
        are unaffected: HighwayEnv computes them from its separate ``observation_type_parking``.
        """
        std = self.config.get("observation_noise", 0)
        if not std:
            return observation
        state = observation["achieved_goal"]
        state = state + self.np_random.normal(0.0, std, state.shape)
        rays = observation["observation"][len(state) :]
        rays = np.clip(rays + self.np_random.normal(0.0, std, rays.shape), 0.0, 1.0)
        noisy = observation.copy()
        noisy["observation"] = np.concatenate([state, rays])
        noisy["achieved_goal"] = state
        return noisy

    def compute_reward(
        self, achieved_goal: np.ndarray, desired_goal: np.ndarray, info: Any, p: float = 0.5
    ) -> float | np.ndarray:
        """Goal term with the opt-in reward variants (#12), plus ``collision_reward`` from
        ``info["crashed"]`` if ``collision_in_compute_reward`` is set, so that HER relabelling
        keeps the crash penalty.

        ``info`` is one dict, or one dict per row when called on a batch.
        """
        goal = super().compute_reward(achieved_goal, desired_goal, info, p)
        reward = goal
        heading_weight = self.config.get("reward_heading_weight")
        if heading_weight is not None:
            features = self.config["observation"]["features"]
            weights = np.where(
                np.isin(features, ["cos_h", "sin_h"]), heading_weight, self.config["reward_weights"]
            )
            reward = -np.power(np.dot(np.abs(achieved_goal - desired_goal), weights), p)
        bonus = self.config.get("reward_success_bonus", 0)
        if bonus:
            reward = reward + bonus * (goal > -self.config["success_goal_reward"])
        if not self.config.get("collision_in_compute_reward", False):
            return reward
        # _reward and _is_success pass {}, so the step reward still adds the penalty only once.
        infos = [info] if isinstance(info, dict) else info
        crashed = np.array([step.get("crashed", False) for step in infos], dtype=float)
        return reward + self.config["collision_reward"] * crashed.reshape(np.shape(reward))

    def _is_success(self, achieved_goal: np.ndarray, desired_goal: np.ndarray) -> bool:
        """HighwayEnv's success, narrowed by any ``success_*_tolerance`` that is set."""
        # The parent's goal term, so that the reward variants don't change what counts as parked.
        goal = ParkingEnv.compute_reward(self, achieved_goal, desired_goal, {})
        success = bool(goal > -self.config["success_goal_reward"])
        position = self.config.get("success_position_tolerance")
        heading = self.config.get("success_heading_tolerance_degrees")
        speed = self.config.get("success_speed_tolerance")
        if not success or (position is None and heading is None and speed is None):
            return success
        # HighwayEnv judges success on its fixed PARKING_OBS, not on the configured observation.
        parking_obs = self.PARKING_OBS["observation"]
        features, scales = parking_obs["features"], parking_obs["scales"]
        achieved = dict(zip(features, np.multiply(achieved_goal, scales), strict=True))
        desired = dict(zip(features, np.multiply(desired_goal, scales), strict=True))
        position_error = np.hypot(achieved["x"] - desired["x"], achieved["y"] - desired["y"])
        cross = achieved["sin_h"] * desired["cos_h"] - achieved["cos_h"] * desired["sin_h"]
        dot = achieved["cos_h"] * desired["cos_h"] + achieved["sin_h"] * desired["sin_h"]
        heading_error = abs(np.degrees(np.arctan2(cross, dot)))
        return bool(
            (position is None or position_error <= position)
            and (heading is None or heading_error <= heading)
            and (speed is None or np.hypot(achieved["vx"], achieved["vy"]) <= speed)
        )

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
        for _ in range(self.config.get("trees_count", 0)):
            self._plant_tree()
        if self.config.get("random_start", False):
            for vehicle in self.controlled_vehicles:
                self._place_at_random_start(vehicle)

    def _place_at_random_start(self, vehicle: Vehicle) -> None:
        """Move the car to a random position in the lot, clear of vehicles, trees and its goal."""
        others = [other for other in self.road.vehicles if other is not vehicle] + self._trees()
        while True:
            vehicle.position = self.np_random.uniform(-START_AREA, START_AREA)
            near_goal = np.linalg.norm(vehicle.position - vehicle.goal.position) < vehicle.LENGTH
            blocked = any(overlaps(vehicle, other, START_CLEARANCE) for other in others)
            if not near_goal and not blocked:
                break
        vehicle.on_state_update()

    def _plant_tree(self) -> None:
        """Add a tree clear of every vehicle and tree, and out of each goal's approach."""
        tree = Tree(self.road, [0.0, 0.0])
        others = self.road.vehicles + self._trees()
        goals = [vehicle.goal.position for vehicle in self.controlled_vehicles]
        while True:
            tree.position = self.np_random.uniform(-START_AREA, START_AREA)
            blocked = any(overlaps(tree, other, START_CLEARANCE) for other in others)
            if not blocked and not any(in_goal_corridor(tree.position, g) for g in goals):
                break
        self.road.objects.append(tree)

    def _trees(self) -> list[Tree]:
        return [o for o in self.road.objects if isinstance(o, Tree)]


def in_goal_corridor(position: np.ndarray, goal: np.ndarray) -> bool:
    """Whether ``position`` lies in the strip from the goal spot's far end to the aisle centre."""
    along = position[1] * np.sign(goal[1])
    return (
        abs(position[0] - goal[0]) < GOAL_CORRIDOR_HALF_WIDTH
        and 0 <= along <= abs(goal[1]) + GOAL_CORRIDOR_HALF_WIDTH
    )


def overlaps(first: RoadObject, second: RoadObject, margin: float = 0.0) -> bool:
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
