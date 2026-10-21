"""Tests for RobustParkingEnv: Gymnasium API, spaces and seeded reproducibility."""

from collections.abc import Iterator
from pathlib import Path

import gymnasium as gym
import numpy as np
import pygame
import pytest
from gymnasium.utils.env_checker import check_env
from stable_baselines3.common import env_checker as sb3_env_checker

from autonomous_parking.environments import ENV_ID, RobustParkingEnv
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
