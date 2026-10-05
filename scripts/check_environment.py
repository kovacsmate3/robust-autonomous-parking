"""Headless smoke test of RobustParkingEnv.

Creates the environment from configs/environment.yaml without rendering, prints
its spaces and an example observation, then runs a few episodes of random
actions. Exits with an error if an action or observation leaves its space.

    uv run python scripts/check_environment.py [--episodes N] [--seed S] [--parked N]
"""

import argparse
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

from autonomous_parking.environments import RobustParkingEnv
from autonomous_parking.utils.config import load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "environment.yaml"
PACKAGES = (
    "gymnasium",
    "highway-env",
    "torch",
    "stable-baselines3",
    "numpy",
    "pandas",
    "matplotlib",
    "pygame-ce",
    "tensorboard",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=5, help="episodes to run (default: 5)")
    parser.add_argument("--seed", type=int, default=42, help="seed of the first episode")
    parser.add_argument("--parked", type=int, help="number of parked vehicles (overrides config)")
    return parser.parse_args()


def run_episode(env: RobustParkingEnv, seed: int) -> tuple[int, float, str]:
    """Run one episode of random actions; return its length, return and outcome."""
    env.reset(seed=seed)
    # reset() rebuilds the action space, so it has to be seeded after every reset.
    env.action_space.seed(seed)

    steps = 0
    episode_return = 0.0
    while True:
        action = env.action_space.sample()
        if action not in env.action_space:
            raise RuntimeError(f"sampled action {action} is outside {env.action_space}")
        observation, reward, terminated, truncated, info = env.step(action)
        if observation not in env.observation_space:
            raise RuntimeError(f"observation at step {steps} is outside the observation space")
        steps += 1
        episode_return += reward
        if terminated or truncated:
            break

    if info["is_success"]:
        outcome = "success"
    elif info["crashed"]:
        outcome = "crash"
    else:
        outcome = "time limit"
    return steps, episode_return, outcome


def main() -> None:
    args = parse_args()

    print(f"Python {sys.version.split()[0]}")
    for package in PACKAGES:
        print(f"  {package:<18} {version(package)}")

    config = load_config(CONFIG_PATH)
    if args.parked is not None:
        config["vehicles_count"] = args.parked

    env = RobustParkingEnv(config)  # no render_mode: nothing is drawn
    try:
        observation, _ = env.reset(seed=args.seed)
        print(f"\nObservation space: {env.observation_space}")
        print(f"Action space:      {env.action_space}")
        print(f"Parked vehicles:   {len(env.road.vehicles) - 1}")
        print(f"\nExample observation after reset(seed={args.seed}):")
        for key, value in observation.items():
            print(f"  {key:<14} {np.round(value, 4) + 0.0}")  # + 0.0 turns -0.0 into 0.0

        print(f"\nRunning {args.episodes} episodes of random actions:")
        for episode in range(args.episodes):
            steps, episode_return, outcome = run_episode(env, args.seed + episode)
            print(
                f"  episode {episode + 1}: {steps:3d} steps, "
                f"return {episode_return:8.2f}, ended by {outcome}"
            )
    finally:
        env.close()

    print("\nEnvironment check passed.")


if __name__ == "__main__":
    main()
