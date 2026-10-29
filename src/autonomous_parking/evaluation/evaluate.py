"""Evaluate a trained run deterministically: ``uv run poe evaluate --run results/models/ppo-seed0``.

The model plays one episode per seed on the environment config it was trained with. Each
episode ends in exactly one outcome: collision if crashed, else success if ``is_success``,
else timeout if truncated (the same rule as docs/environment.md). Writes
``episodes.csv`` (one row per seed) and ``summary.csv`` to ``<run>/evaluation/``.

Every episode is also judged on the three success definitions of ``definitions.py`` (#54),
loose, strict and stable, from the logged trajectory: ``success_loose``, ``success_strict``
and ``success_stable`` with the steps of the first touch and of stable success, the speed at
both, the path efficiency and the action roughness. ``summary.csv`` holds their means and a
Wilson 95% interval for each rate. ``--termination stable`` ends the rollout on a crash, on
stable success or at the duration instead of the run's own success check, so one rollout
judges all three definitions; the loose verdict equals the default (``trained``) one, since
the policy is deterministic and the trajectory up to the first touch is the same. The output
then goes to ``<run>/evaluation-stable/``, and ``success`` means stable success.
``--definitions p=1.0,h=10,v=0.5,k=5`` changes the strict position (m), heading (degrees) and
speed (m/s) tolerances and the stable hold (steps); a changed value is appended to the
output directory and recorded in ``summary.csv`` like a ``--set`` key.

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
from autonomous_parking.evaluation.definitions import (
    loose_success,
    stable_success,
    strict_success,
)
from autonomous_parking.training.train import ALGORITHMS, MODEL_FILE, RUN_FILE
from autonomous_parking.utils.config import load_config

ENVIRONMENT_CONFIG = Path("configs/environment.yaml")
# Strict position (m), heading (degrees) and speed (m/s) tolerances, and the stable hold (steps).
DEFINITIONS = {"p": 1.0, "h": 10.0, "v": 0.5, "k": 5}
# Tolerances no pose meets, so the environment never ends an episode on success.
NEVER = dict.fromkeys(
    ("success_position_tolerance", "success_heading_tolerance_degrees", "success_speed_tolerance"),
    -1,
)
TRAJECTORY = (
    "x",
    "y",
    "vx",
    "vy",
    "heading",
    "goal_x",
    "goal_y",
    "goal_heading",
    "crashed",
    "goal_term",
)
RATES = ("success_loose", "success_strict", "success_stable")
MEANS = (
    "episode_length_steps",
    "return",
    "final_position_error_m",
    "final_heading_error_deg",
    "path_length_m",
    "first_touch_step",
    "stable_step",
    "speed_at_first_touch",
    "final_speed",
    "path_efficiency",
    "action_roughness",
)


def run_episode(
    env: RobustParkingEnv,
    model: BaseAlgorithm,
    seed: int,
    definitions: dict[str, float] = DEFINITIONS,
    *,
    reverse_parking: bool = False,
    threshold: float = 0.12,
    stable: bool = False,
) -> dict[str, Any]:
    """One deterministic episode; with ``stable`` it ends on stable success instead of the
    environment's own, which must then never terminate on success (see ``NEVER``)."""
    observation, _ = env.reset(seed=seed)
    parking = env.unwrapped
    vehicle = parking.vehicle
    log: dict[str, list] = {key: [] for key in TRAJECTORY}
    actions = []

    def record() -> None:
        goal = parking.observation_type_parking.observe()
        row = (
            *vehicle.position,
            *vehicle.velocity,
            vehicle.heading,
            *vehicle.goal.position,
            vehicle.goal.heading,
            vehicle.crashed,
            float(parking._goal_term(goal["achieved_goal"], goal["desired_goal"])),
        )
        for key, value in zip(TRAJECTORY, row, strict=True):
            log[key].append(value)

    strict_kwargs = {key: definitions[key] for key in "phv"} | {"reverse_parking": reverse_parking}
    record()
    episode_return, done = 0.0, False
    while not done:
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)
        actions.append(action)
        record()
        episode_return += float(reward)
        held = stable and stable_success(log, k=definitions["k"], **strict_kwargs)[0]
        done = terminated or truncated or held
    loose, first_touch = loose_success(log, threshold)
    strict, _ = strict_success(log, **strict_kwargs)
    held, stable_step = stable_success(log, k=definitions["k"], **strict_kwargs)
    collision = bool(info["crashed"])
    success = (held if stable else bool(info["is_success"])) and not collision
    positions = np.column_stack([log["x"], log["y"]])
    path_length = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
    goal = vehicle.goal
    straight = float(np.linalg.norm(goal.position - positions[0]))
    speed = np.hypot(log["vx"], log["vy"])
    heading_error = (vehicle.heading - goal.heading + np.pi) % (2 * np.pi) - np.pi
    return {
        "seed": seed,
        "success": success,
        "collision": collision,
        "timeout": bool(truncated) and not (success or collision),
        "episode_length_steps": len(actions),
        "return": episode_return,
        "final_position_error_m": float(np.linalg.norm(vehicle.position - goal.position)),
        "final_heading_error_deg": float(abs(np.rad2deg(heading_error))),
        "path_length_m": path_length,
        "success_loose": loose,
        "success_strict": strict,
        "success_stable": held,
        "first_touch_step": first_touch,
        "stable_step": stable_step,
        "speed_at_first_touch": float(speed[first_touch]) if loose else np.nan,
        "final_speed": float(speed[-1]),
        "path_efficiency": straight / path_length if path_length else np.nan,
        "action_roughness": (
            float(np.abs(np.diff(actions, axis=0)).mean()) if len(actions) > 1 else np.nan
        ),
    }


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval (95% for z=1.96) of a rate; NaNs without episodes."""
    if not n:
        return np.nan, np.nan
    p, z2 = successes / n, z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return centre - half, centre + half


def evaluate(
    run_dir: Path,
    seeds: list[int],
    output: Path | None = None,
    overrides: dict[str, Any] | None = None,
    termination: str = "trained",
    definitions: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run the saved model once per seed, write the CSVs and return the summary.

    ``overrides`` replaces environment config keys of the run for this evaluation;
    ``definitions`` replaces strict and stable thresholds (see ``DEFINITIONS``).
    """
    run = load_config(run_dir / RUN_FILE)
    overrides = overrides or {}
    if overrides:
        # HighwayEnv accepts any key, so a misspelt one would silently change nothing. Keys of
        # the current environment.yaml count too, so older runs can be tested on newer features.
        known = run["environment"].keys() | load_config(ENVIRONMENT_CONFIG).keys()
        if unknown := sorted(overrides.keys() - known):
            raise ValueError(f"unknown environment config keys: {unknown}")
    definitions = definitions or {}
    if unknown := sorted(definitions.keys() - DEFINITIONS.keys()):
        raise ValueError(f"unknown definition thresholds: {unknown}")
    changed = {key: value for key, value in definitions.items() if value != DEFINITIONS[key]}
    if termination not in ("trained", "stable"):
        raise ValueError(f"termination must be 'trained' or 'stable', not {termination!r}")
    stable = termination == "stable"
    environment = run["environment"] | overrides
    env = RobustParkingEnv(environment | (NEVER if stable else {}))
    try:
        # A model trained with HerReplayBuffer can only be rebuilt with an environment.
        model = ALGORITHMS[run["algorithm"]].load(run_dir / MODEL_FILE, env=env, device="cpu")
        episodes = pd.DataFrame(
            [
                run_episode(
                    env,
                    model,
                    seed,
                    DEFINITIONS | changed,
                    reverse_parking=environment.get("reverse_parking", False),
                    threshold=environment.get("success_goal_reward", 0.12),
                    stable=stable,
                )
                for seed in seeds
            ]
        )
    finally:
        env.close()
    summary = {
        "episodes": len(episodes),
        "success_rate": episodes["success"].mean(),
        "collision_rate": episodes["collision"].mean(),
        "timeout_rate": episodes["timeout"].mean(),
        **{f"mean_{column}": episodes[column].mean() for column in MEANS},
    }
    for rate in RATES:
        low, high = wilson_interval(int(episodes[rate].sum()), len(episodes))
        summary |= {f"{rate}_rate": episodes[rate].mean(), f"{rate}_low": low, f"{rate}_high": high}
    suffix = "".join(f"-{key}={value}" for key, value in (overrides | changed).items())
    output = output or run_dir / f"evaluation{'-stable' if stable else ''}{suffix}"
    output.mkdir(parents=True, exist_ok=True)
    episodes.to_csv(output / "episodes.csv", index=False)
    pd.DataFrame([overrides | changed | summary]).to_csv(output / "summary.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="run directory from poe train")
    parser.add_argument("--episodes", type=int, default=100)
    # Held-out seeds, outside the training seed range 0-999999.
    parser.add_argument("--first-seed", type=int, default=1_000_000, help="seeds are consecutive")
    parser.add_argument(
        "--output", type=Path, help="default: <run>/evaluation[-stable][-KEY=VALUE...]"
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="change an environment config key, e.g. vehicles_count=10; repeatable",
    )
    parser.add_argument(
        "--termination",
        choices=("trained", "stable"),
        default="trained",
        help="end episodes on the run's own success (trained) or on stable success (stable)",
    )
    parser.add_argument(
        "--definitions",
        default="",
        metavar="p=1.0,h=10,v=0.5,k=5",
        help="strict position (m), heading (deg) and speed (m/s) tolerances; stable hold (steps)",
    )
    args = parser.parse_args()
    overrides = {}
    for item in args.set:
        key, separator, value = item.partition("=")
        if not separator:
            parser.error(f"--set expects KEY=VALUE, got {item!r}")
        overrides[key] = yaml.safe_load(value)
    definitions = {}
    for item in filter(None, args.definitions.split(",")):
        key, separator, value = item.partition("=")
        if not separator or key not in DEFINITIONS:
            parser.error(f"--definitions expects p=, h=, v= or k= values, got {item!r}")
        definitions[key] = yaml.safe_load(value)
    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    summary = evaluate(args.run, seeds, args.output, overrides, args.termination, definitions)
    for key, value in summary.items():
        print(f"{key:<30} {value:.4g}")


if __name__ == "__main__":
    main()
