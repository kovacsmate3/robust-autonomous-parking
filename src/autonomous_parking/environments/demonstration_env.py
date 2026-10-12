"""An opt-in parking task for recorded human and imitation-policy rollouts."""

from copy import deepcopy
from typing import Any

import gymnasium as gym
import numpy as np
from highway_env.envs.common.observation import LidarObservation, ObservationType

from autonomous_parking.environments.parking_env import RobustParkingEnv

type Observation = dict[str, np.ndarray]


class GoalWithProximity(ObservationType):
    """Keep goal observations and add normalized, world-aligned obstacle distances."""

    def __init__(self, env: RobustParkingEnv, goal: ObservationType) -> None:
        super().__init__(env)
        self.goal = goal
        settings = env.config["collection"]
        self.lidar = LidarObservation(
            env, cells=settings["proximity_cells"], maximum_range=settings["proximity_range"]
        )

    def space(self) -> gym.spaces.Dict:
        return gym.spaces.Dict(
            {
                **self.goal.space().spaces,
                "proximity": gym.spaces.Box(0, 1, (self.lidar.cells,), dtype=np.float32),
            }
        )

    def observe(self) -> Observation:
        return {
            **self.goal.observe(),
            "proximity": np.clip(self.lidar.observe()[:, 0], 0, 1).astype(np.float32),
        }


class DemonstrationParkingEnv(RobustParkingEnv):
    """Single-car parking with obstacle sensing and a sustained, stationary success.

    The original RobustParkingEnv and parking-v0 comparison are unaffected. All
    controllers evaluated here use the same observation and termination contract.
    """

    @classmethod
    def default_config(cls) -> dict[str, Any]:
        config = super().default_config()
        config["collection"] = {
            "proximity_cells": 16,
            "proximity_range": 50.0,
            "position_tolerance": 0.75,
            "heading_tolerance_degrees": 10.0,
            "speed_tolerance": 0.2,
            "hold_seconds": 1.0,
        }
        config["collection_start"] = None
        return config

    def __init__(self, config: dict[str, Any] | None = None, render_mode: str | None = None):
        config = deepcopy(config or {})
        supplied = config.get("collection", {})
        defaults = self.default_config()["collection"]
        if not isinstance(supplied, dict) or set(supplied) - set(defaults):
            raise ValueError("collection must contain only supported setting names")
        settings = {**defaults, **supplied}
        for key, value in settings.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"collection.{key} must be a positive number")
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"collection.{key} must be a positive finite number")
        cells = settings["proximity_cells"]
        if not isinstance(cells, int) or not 4 <= cells <= 128:
            raise ValueError("proximity_cells must be an integer between 4 and 128")
        if settings["heading_tolerance_degrees"] > 180:
            raise ValueError("heading_tolerance_degrees must not exceed 180")
        if config.get("controlled_vehicles", 1) != 1:
            raise ValueError("demonstration collection supports exactly one controlled car")
        if config.get("manual_control", False):
            raise ValueError("use explicit actions, not HighwayEnv manual_control")
        defaults = self.default_config()
        simulation = config.get("simulation_frequency", defaults["simulation_frequency"])
        policy = config.get("policy_frequency", defaults["policy_frequency"])
        if not all(
            isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (simulation, policy)
        ):
            raise ValueError("simulation and policy frequencies must be positive integers")
        if simulation % policy:
            raise ValueError("simulation_frequency must be a multiple of policy_frequency")
        duration = config.get("duration", defaults["duration"])
        if (
            not isinstance(duration, (int, float))
            or isinstance(duration, bool)
            or not np.isfinite(duration)
            or duration <= 0
        ):
            raise ValueError("duration must be positive and finite")
        parked = config.get("vehicles_count", 0)
        if not isinstance(parked, int) or isinstance(parked, bool) or not 0 <= parked <= 26:
            raise ValueError("vehicles_count must be an integer between 0 and 26")
        if config.get("observation", {}).get("type", "KinematicsGoal") != "KinematicsGoal":
            raise ValueError("collection requires KinematicsGoal observations")
        if config.get("action", {}).get("type", "ContinuousAction") != "ContinuousAction":
            raise ValueError("collection requires ContinuousAction")
        config["collection"] = settings
        config["manual_control"] = False
        self.parked_seconds = 0.0
        super().__init__(config, render_mode)
        if self.action_space.shape != (2,):
            self.close()
            raise ValueError("collection requires acceleration and steering actions")

    def define_spaces(self) -> None:
        super().define_spaces()
        self.observation_type = GoalWithProximity(self, self.observation_type)
        self.observation_space = self.observation_type.space()

    def _reset(self) -> None:
        self.parked_seconds = 0.0
        super()._reset()
        start = self.config["collection_start"]
        if start is not None:
            values = np.asarray(start, dtype=float)
            if values.shape != (3,) or not np.isfinite(values).all():
                raise ValueError(
                    "collection_start must be [longitudinal, lateral, heading_degrees]"
                )
            goal = self.vehicle.goal
            forward = np.array([np.cos(goal.heading), np.sin(goal.heading)])
            lateral = np.array([-forward[1], forward[0]])
            self.vehicle.position = goal.position + values[0] * forward + values[1] * lateral
            self.vehicle.heading = goal.heading + np.deg2rad(values[2])

    def parking_metrics(self) -> dict[str, float | bool]:
        vehicle, goal = self.vehicle, self.vehicle.goal
        delta = vehicle.position - goal.position
        heading = (vehicle.heading - goal.heading + np.pi) % (2 * np.pi) - np.pi
        corners = np.array(
            [
                [x, y]
                for x in (-vehicle.LENGTH / 2, vehicle.LENGTH / 2)
                for y in (-vehicle.WIDTH / 2, vehicle.WIDTH / 2)
            ]
        )
        rotation = np.array(
            [
                [np.cos(vehicle.heading), -np.sin(vehicle.heading)],
                [np.sin(vehicle.heading), np.cos(vehicle.heading)],
            ]
        )
        corners = corners @ rotation.T + vehicle.position
        lane = goal.lane
        coordinates = [lane.local_coordinates(corner) for corner in corners]
        contained = all(
            -1e-9 <= longitudinal <= lane.length + 1e-9 and abs(lateral) <= lane.width / 2 + 1e-9
            for longitudinal, lateral in coordinates
        )
        return {
            "position_error": float(np.linalg.norm(delta)),
            "heading_error_degrees": float(abs(np.rad2deg(heading))),
            "speed": float(vehicle.speed),
            "contained": contained,
            "parked_seconds": self.parked_seconds,
        }

    def parking_pose_is_valid(self) -> bool:
        metrics, settings = self.parking_metrics(), self.config["collection"]
        return bool(
            not self.vehicle.crashed
            and metrics["contained"]
            and metrics["position_error"] <= settings["position_tolerance"]
            and metrics["heading_error_degrees"] <= settings["heading_tolerance_degrees"]
            and abs(metrics["speed"]) <= settings["speed_tolerance"]
        )

    def _is_success(self, achieved_goal: np.ndarray, desired_goal: np.ndarray) -> bool:
        return bool(
            self.parking_pose_is_valid()
            and self.parked_seconds + 1e-9 >= self.config["collection"]["hold_seconds"]
        )

    def _is_terminated(self) -> bool:
        self.parked_seconds = (
            self.parked_seconds + 1 / self.config["policy_frequency"]
            if self.parking_pose_is_valid()
            else 0.0
        )
        return bool(self.vehicle.crashed or self._is_success(None, None))

    def _info(self, obs: Observation, action: np.ndarray) -> dict[str, Any]:
        return {**super()._info(obs, action), **self.parking_metrics()}
