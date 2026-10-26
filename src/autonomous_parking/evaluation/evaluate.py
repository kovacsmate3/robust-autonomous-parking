"""Evaluate a trained run deterministically: ``uv run poe evaluate --run results/models/ppo-seed0``.

The model plays one episode per seed on the environment config it was trained with. Each
episode ends in exactly one outcome: collision if crashed, else success if ``is_success``,
else timeout if truncated (the same rule as docs/environment.md). Writes
``episodes.csv`` (one row per seed) and ``summary.csv`` to ``<run>/evaluation/``.

``--set KEY=VALUE`` changes an environment config key for this evaluation only, to test the
model on scenarios it was not trained on, e.g. ``--set vehicles_count=10``. The CSVs then go to
``<run>/evaluation-vehicles_count=10/``, and ``summary.csv`` gets a column per changed key.
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from stable_baselines3.common.base_class import BaseAlgorithm

from autonomous_parking.environments import RobustParkingEnv
from autonomous_parking.training.train import ALGORITHMS, MODEL_FILE, RUN_FILE
from autonomous_parking.utils.config import load_config

ENVIRONMENT_CONFIG = Path("configs/environment.yaml")
MEANS = (
    "episode_length_steps",
    "return",
    "final_position_error_m",
    "final_heading_error_deg",
    "path_length_m",
)


def run_episode(env: RobustParkingEnv, model: BaseAlgorithm, seed: int) -> dict[str, Any]:
    observation, _ = env.reset(seed=seed)
    vehicle = env.unwrapped.vehicle
    position = vehicle.position.copy()
    steps, episode_return, path_length = 0, 0.0, 0.0
    done = False
    while not done:
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)
        path_length += float(np.linalg.norm(vehicle.position - position))
        position = vehicle.position.copy()
        steps += 1
        episode_return += float(reward)
        done = terminated or truncated
    goal = vehicle.goal
    heading_error = (vehicle.heading - goal.heading + np.pi) % (2 * np.pi) - np.pi
    collision = bool(info["crashed"])
    success = bool(info["is_success"]) and not collision
    return {
        "seed": seed,
        "success": success,
        "collision": collision,
        "timeout": bool(truncated) and not (success or collision),
        "episode_length_steps": steps,
        "return": episode_return,
        "final_position_error_m": float(np.linalg.norm(vehicle.position - goal.position)),
        "final_heading_error_deg": float(abs(np.rad2deg(heading_error))),
        "path_length_m": path_length,
    }


def evaluate(
    run_dir: Path,
    seeds: list[int],
    output: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the saved model once per seed, write the CSVs and return the summary.

    ``overrides`` replaces environment config keys of the run for this evaluation.
    """
    run = load_config(run_dir / RUN_FILE)
    overrides = overrides or {}
    if overrides:
        # HighwayEnv accepts any key, so a misspelt one would silently change nothing. Keys of
        # the current environment.yaml count too, so older runs can be tested on newer features.
        known = run["environment"].keys() | load_config(ENVIRONMENT_CONFIG).keys()
        if unknown := sorted(overrides.keys() - known):
            raise ValueError(f"unknown environment config keys: {unknown}")
    env = RobustParkingEnv(run["environment"] | overrides)
    try:
        # A model trained with HerReplayBuffer can only be rebuilt with an environment.
        model = ALGORITHMS[run["algorithm"]].load(run_dir / MODEL_FILE, env=env, device="cpu")
        episodes = pd.DataFrame([run_episode(env, model, seed) for seed in seeds])
    finally:
        env.close()
    summary = {
        "episodes": len(episodes),
        "success_rate": episodes["success"].mean(),
        "collision_rate": episodes["collision"].mean(),
        "timeout_rate": episodes["timeout"].mean(),
        **{f"mean_{column}": episodes[column].mean() for column in MEANS},
    }
    suffix = "".join(f"-{key}={value}" for key, value in overrides.items())
    output = output or run_dir / f"evaluation{suffix}"
    output.mkdir(parents=True, exist_ok=True)
    episodes.to_csv(output / "episodes.csv", index=False)
    pd.DataFrame([overrides | summary]).to_csv(output / "summary.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="run directory from poe train")
    parser.add_argument("--episodes", type=int, default=100)
    # Held-out seeds, outside the training seed range 0-999999.
    parser.add_argument("--first-seed", type=int, default=1_000_000, help="seeds are consecutive")
    parser.add_argument("--output", type=Path, help="default: <run>/evaluation[-KEY=VALUE...]")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="change an environment config key, e.g. vehicles_count=10; repeatable",
    )
    args = parser.parse_args()
    overrides = {}
    for item in args.set:
        key, separator, value = item.partition("=")
        if not separator:
            parser.error(f"--set expects KEY=VALUE, got {item!r}")
        overrides[key] = yaml.safe_load(value)
    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    for key, value in evaluate(args.run, seeds, args.output, overrides).items():
        print(f"{key:<30} {value:.4g}")


if __name__ == "__main__":
    main()
