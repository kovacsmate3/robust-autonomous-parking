"""Tests for RobustParkingEnv: Gymnasium API, spaces and seeded reproducibility."""

from collections.abc import Iterator
from pathlib import Path

import gymnasium as gym
import numpy as np
import pygame
import pytest
from gymnasium.utils.env_checker import check_env
from highway_env.vehicle.kinematics import Vehicle
from stable_baselines3.common import env_checker as sb3_env_checker

from autonomous_parking.environments import ENV_ID, RobustParkingEnv
from autonomous_parking.environments.parking_env import (
    START_AREA,
    START_CLEARANCE,
    Tree,
    in_goal_corridor,
    overlaps,
)
from autonomous_parking.environments.seeds import TEST_SEEDS, TRAIN_SEEDS
from autonomous_parking.utils.config import load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "environment.yaml"
GOAL_KEYS = {"observation", "achieved_goal", "desired_goal"}

type Observation = dict[str, np.ndarray]


@pytest.fixture
def env() -> Iterator[RobustParkingEnv]:
    environment = RobustParkingEnv()
    yield environment
    environment.close()


def assert_same_observation(first: Observation, second: Observation) -> None:
    assert first.keys() == second.keys()
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])


def fixed_actions(count: int = 20) -> np.ndarray:
    return np.random.default_rng(0).uniform(-1.0, 1.0, size=(count, 2)).astype(np.float32)


def test_env_can_be_created_directly(env: RobustParkingEnv) -> None:
    assert isinstance(env, gym.Env)
    assert env.unwrapped is env


def test_env_is_registered_with_gymnasium() -> None:
    made = gym.make(ENV_ID)
    try:
        assert isinstance(made.unwrapped, RobustParkingEnv)
    finally:
        made.close()


def test_reset_returns_observation_and_info(env: RobustParkingEnv) -> None:
    observation, info = env.reset(seed=0)

    assert observation in env.observation_space
    assert isinstance(info, dict)


def test_observation_is_a_goal_dict_of_six_features(env: RobustParkingEnv) -> None:
    observation, _ = env.reset(seed=0)

    assert isinstance(env.observation_space, gym.spaces.Dict)
    assert set(env.observation_space.spaces) == GOAL_KEYS
    assert set(observation) == GOAL_KEYS
    for key in GOAL_KEYS:
        assert observation[key].shape == (6,)
        assert observation[key].dtype == np.float64
    np.testing.assert_array_equal(observation["observation"], observation["achieved_goal"])


def test_action_space_is_continuous_acceleration_and_steering(env: RobustParkingEnv) -> None:
    space = env.action_space

    assert isinstance(space, gym.spaces.Box)
    assert space.shape == (2,)
    assert space.dtype == np.float32
    np.testing.assert_array_equal(space.low, [-1.0, -1.0])
    np.testing.assert_array_equal(space.high, [1.0, 1.0])


def test_step_returns_gymnasium_five_tuple(env: RobustParkingEnv) -> None:
    env.reset(seed=0)

    result = env.step(env.action_space.sample())

    assert len(result) == 5
    observation, reward, terminated, truncated, info = result
    assert observation in env.observation_space
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert {"is_success", "crashed", "speed"} <= info.keys()


def test_same_seed_reproduces_scenario(env: RobustParkingEnv) -> None:
    first, _ = env.reset(seed=42)
    second, _ = env.reset(seed=42)
    assert_same_observation(first, second)

    other = RobustParkingEnv()
    try:
        third, _ = other.reset(seed=42)
    finally:
        other.close()
    assert_same_observation(first, third)


def test_same_seed_reproduces_rollout(env: RobustParkingEnv) -> None:
    other = RobustParkingEnv()
    try:
        env.reset(seed=42)
        other.reset(seed=42)
        for action in fixed_actions():
            observation, reward, terminated, truncated, _ = env.step(action)
            expected, expected_reward, *_ = other.step(action)
            assert_same_observation(observation, expected)
            assert reward == expected_reward
            if terminated or truncated:
                break
    finally:
        other.close()


def test_different_seeds_give_different_scenarios(env: RobustParkingEnv) -> None:
    first, _ = env.reset(seed=1)
    second, _ = env.reset(seed=2)

    assert any(not np.array_equal(first[key], second[key]) for key in first)


def test_unseeded_resets_continue_the_seeded_sequence(env: RobustParkingEnv) -> None:
    other = RobustParkingEnv()
    try:
        assert_same_observation(env.reset(seed=42)[0], other.reset(seed=42)[0])
        for _ in range(3):
            assert_same_observation(env.reset()[0], other.reset()[0])
    finally:
        other.close()


def test_episode_ends_under_random_actions() -> None:
    environment = RobustParkingEnv({"duration": 4})  # 4 s at 5 Hz: about 20 steps
    try:
        environment.reset(seed=0)
        environment.action_space.seed(0)
        for _ in range(25):
            *_, terminated, truncated, _ = environment.step(environment.action_space.sample())
            if terminated or truncated:
                break
        assert terminated or truncated
    finally:
        environment.close()


def test_default_env_matches_upstream_parking_v0(env: RobustParkingEnv) -> None:
    upstream = gym.make("parking-v0").unwrapped
    try:
        assert env.observation_space == upstream.observation_space
        assert env.action_space == upstream.action_space
        assert env.config == upstream.config

        assert_same_observation(env.reset(seed=42)[0], upstream.reset(seed=42)[0])
        for action in fixed_actions(5):
            observation, reward, *_ = env.step(action)
            expected, expected_reward, *_ = upstream.step(action)
            assert_same_observation(observation, expected)
            assert reward == expected_reward
    finally:
        upstream.close()


def test_parked_vehicles_come_from_config() -> None:
    environment = RobustParkingEnv({"vehicles_count": 10})  # same as parking-parked-v0
    try:
        observation, _ = environment.reset(seed=0)
        assert len(environment.road.vehicles) == 11  # the car plus 10 parked vehicles
        assert observation in environment.observation_space
    finally:
        environment.close()


def scenario(environment: RobustParkingEnv) -> list[tuple[float, ...]]:
    """Pose of every vehicle and of the goal."""
    goal = environment.controlled_vehicles[0].goal
    objects = [*environment.road.vehicles, goal]
    return [(*o.position, o.heading) for o in objects]


def test_randomized_scenario_is_reproducible_from_seed() -> None:
    config = {"random_start": True, "vehicles_count_range": [0, 20]}
    first, second = RobustParkingEnv(config), RobustParkingEnv(config)
    try:
        first.reset(seed=7)
        expected = scenario(first)
        second.reset(seed=7)
        assert scenario(second) == expected
        first.reset(seed=8)
        assert scenario(first) != expected
        first.reset(seed=7)
        assert scenario(first) == expected
    finally:
        first.close()
        second.close()


def gap(first: Vehicle, second: Vehicle) -> float:
    """Shortest distance between the outlines of two vehicles that do not overlap."""

    def to_outline(point: np.ndarray, outline: np.ndarray) -> float:
        starts, edges = outline[:-1], np.diff(outline, axis=0)
        t = np.clip(np.sum((point - starts) * edges, axis=1) / np.sum(edges**2, axis=1), 0, 1)
        return float(np.min(np.linalg.norm(starts + t[:, None] * edges - point, axis=1)))

    a, b = first.polygon(), second.polygon()
    return min(*(to_outline(p, b) for p in a[:-1]), *(to_outline(p, a) for p in b[:-1]))


def test_random_start_is_in_the_lot_and_clear_of_parked_vehicles() -> None:
    environment = RobustParkingEnv({"random_start": True, "vehicles_count": 26})
    try:
        for seed in range(50):
            environment.reset(seed=seed)
            car, *parked = environment.road.vehicles
            assert len(parked) == 26
            assert np.all(np.abs(car.position) <= START_AREA)
            assert not any(overlaps(car, other) for other in parked)
            assert min(gap(car, other) for other in parked) >= START_CLEARANCE - 1e-9
            *_, info = environment.step(np.zeros(2, dtype=np.float32))  # standing still
            assert not info["crashed"]
    finally:
        environment.close()


def test_random_start_moves_the_car_away_from_the_origin() -> None:
    environment = RobustParkingEnv({"random_start": True})
    try:
        starts = {tuple(environment.reset(seed=seed)[0]["observation"][:2]) for seed in range(10)}
        assert len(starts) == 10
    finally:
        environment.close()


def test_parked_vehicle_count_is_drawn_from_the_range() -> None:
    environment = RobustParkingEnv({"vehicles_count_range": [2, 5]})
    try:
        counts = set()
        for seed in range(40):
            environment.reset(seed=seed)
            counts.add(len(environment.road.vehicles) - 1)
        assert counts == {2, 3, 4, 5}
        assert environment.config["vehicles_count"] == 0
    finally:
        environment.close()


def trees(environment: RobustParkingEnv) -> list[Tree]:
    return [o for o in environment.road.objects if isinstance(o, Tree)]


def test_trees_are_clear_of_vehicles_each_other_and_the_goal_approach() -> None:
    environment = RobustParkingEnv({"random_start": True, "vehicles_count": 10, "trees_count": 8})
    try:
        for seed in range(30):
            environment.reset(seed=seed)
            planted = trees(environment)
            goal = environment.vehicle.goal.position
            assert len(planted) == 8
            for i, tree in enumerate(planted):
                assert np.all(np.abs(tree.position) <= START_AREA)
                assert not in_goal_corridor(tree.position, goal)
                others = [*environment.road.vehicles, *planted[:i], *planted[i + 1 :]]
                assert min(gap(tree, other) for other in others) >= START_CLEARANCE - 1e-9
    finally:
        environment.close()


def test_trees_are_reproducible_from_seed() -> None:
    environment = RobustParkingEnv({"trees_count": 5})
    try:
        environment.reset(seed=3)
        expected = [tuple(tree.position) for tree in trees(environment)]
        environment.reset(seed=4)
        assert [tuple(tree.position) for tree in trees(environment)] != expected
        environment.reset(seed=3)
        assert [tuple(tree.position) for tree in trees(environment)] == expected
    finally:
        environment.close()


def test_driving_into_a_tree_is_a_crash(env: RobustParkingEnv) -> None:
    env.reset(seed=0)
    env.vehicle.heading = 0.0
    env.road.objects.append(Tree(env.road, [6.0, 0.0]))

    for _ in range(20):
        *_, terminated, _, info = env.step(np.array([1.0, 0.0], dtype=np.float32))
        if terminated:
            break
    assert info["crashed"]


def test_train_and_test_seeds_are_disjoint() -> None:
    assert len(TRAIN_SEEDS) > 0
    assert len(TEST_SEEDS) > 0
    assert TRAIN_SEEDS.stop <= TEST_SEEDS.start or TEST_SEEDS.stop <= TRAIN_SEEDS.start


def test_yaml_config_builds_a_working_env() -> None:
    config = load_config(CONFIG_PATH)
    environment = RobustParkingEnv(config)
    try:
        for key, value in config.items():
            if key != "observation":
                assert environment.config[key] == value
        features = config["observation"]["features"]
        assert environment.config["observation"]["features"] == list(features)
        assert environment.config["observation"]["scales"] == list(features.values())

        environment.reset(seed=0)
        observation, *_ = environment.step(environment.action_space.sample())
        assert observation in environment.observation_space
    finally:
        environment.close()


def test_obstacle_config_only_adds_obstacles_and_proximity() -> None:
    config = load_config(CONFIG_PATH)
    obstacles = load_config(CONFIG_PATH.with_name("environment_obstacles.yaml"))
    environment = RobustParkingEnv(obstacles)
    proximity = obstacles["observation"].pop("proximity")
    assert obstacles == {**config, "vehicles_count": 10, "trees_count": 5}
    try:
        observation, _ = environment.reset(seed=0)
        assert observation["observation"].shape == (6 + proximity["cells"],)
    finally:
        environment.close()


def test_strict_config_only_tightens_success_and_weights_velocity() -> None:
    config = load_config(CONFIG_PATH)
    strict = load_config(CONFIG_PATH.with_name("environment_strict.yaml"))
    assert strict == {
        **config,
        "reward_weights": [1, 0.3, 0.05, 0.05, 0.02, 0.02],
        "success_position_tolerance": 1.0,
        "success_heading_tolerance_degrees": 10,
        "success_speed_tolerance": 0.5,
        "success_reward": 0,
        "reverse_parking": False,
    }


def test_strict_obstacle_config_only_tightens_success_and_the_lidar() -> None:
    obstacles = load_config(CONFIG_PATH.with_name("environment_obstacles.yaml"))
    strict = load_config(CONFIG_PATH.with_name("environment_obstacles_strict.yaml"))
    proximity = {"cells": 16, "maximum_range": 20, "ego_frame": True}
    assert strict == {
        **obstacles,
        "observation": {**obstacles["observation"], "proximity": proximity},
        "reward_weights": [1, 0.3, 0.02, 0.02, 0.02, 0.02],
        "success_position_tolerance": 1.0,
        "success_heading_tolerance_degrees": 10,
        "success_speed_tolerance": 0.5,
        "success_reward": 0,
        "reverse_parking": True,
    }
    environment = RobustParkingEnv(strict)
    try:
        observation, _ = environment.reset(seed=0)
        assert observation["observation"].shape == (6 + proximity["cells"],)
    finally:
        environment.close()


def test_yaml_config_equals_upstream_parking_v0() -> None:
    environment = RobustParkingEnv(load_config(CONFIG_PATH))
    upstream = gym.make("parking-v0").unwrapped
    try:
        assert environment.config["observation"] == upstream.config["observation"]
    finally:
        environment.close()
        upstream.close()


def test_features_cannot_be_given_with_separate_scales() -> None:
    observation = {"type": "KinematicsGoal", "features": {"x": 100}, "scales": [100]}
    with pytest.raises(ValueError, match=r"observation\.scales"):
        RobustParkingEnv({"observation": observation})


def test_rgb_array_render_draws_a_frame() -> None:
    environment = RobustParkingEnv(render_mode="rgb_array")
    try:
        environment.reset(seed=0)
        try:
            frame = environment.render()
        except pygame.error as error:
            pytest.skip(f"no video device available for rendering: {error}")
        assert frame.shape == (300, 600, 3)
        assert frame.dtype == np.uint8
        assert frame.min() != frame.max()  # something was drawn
    finally:
        environment.close()


# The observation bounds are infinite because HighwayEnv defines them that way;
# the checker only warns about it. Bounding them is part of finalizing the spaces.
@pytest.mark.filterwarnings("ignore:.*A Box observation space (minimum|maximum) value")
def test_passes_gymnasium_env_checker(env: RobustParkingEnv) -> None:
    check_env(env, skip_render_check=True)


def check_goal_reward_within_tolerance(
    obs: Observation, env: RobustParkingEnv, reward: float, info: dict
) -> None:
    """SB3's goal-env reward check, comparing scalar and batched rewards within a tolerance."""
    achieved, desired = obs["achieved_goal"], obs["desired_goal"]
    assert reward == env.compute_reward(achieved, desired, info)
    batch = env.compute_reward(np.stack([achieved] * 2), np.stack([desired] * 2), [info] * 2)
    assert batch.shape == (2,)
    np.testing.assert_allclose(batch, reward)


def test_passes_stable_baselines3_env_checker(
    env: RobustParkingEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    # SB3 compares these with ==, but np.dot sums 1-D and 2-D goals in a different
    # order, so about 10% of steps differ in the last bit.
    monkeypatch.setattr(
        sb3_env_checker, "_check_goal_env_compute_reward", check_goal_reward_within_tolerance
    )
    sb3_env_checker.check_env(env)
