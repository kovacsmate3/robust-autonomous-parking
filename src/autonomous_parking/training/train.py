"""Train PPO, SAC or DDPG on RobustParkingEnv: ``uv run poe train --algo ppo --seed 0``.

Each run writes to ``results/models/<name>/``: the model, ``run.yaml`` (algorithm, seed,
commit, environment config, algorithm config and any curriculum) and one training
``Monitor`` CSV per environment. TensorBoard logs, including ``rollout/success_rate``, go to
``results/logs/<name>_<n>/``. ``n_envs`` in the algorithm config (default 1) steps that many
environments in parallel processes. ``--set success_reward=5`` trains on a changed
environment, which ``run.yaml`` records; ``--curriculum`` overrides keys stage by stage.
"""

import argparse
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from stable_baselines3 import DDPG, PPO, SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import SubprocVecEnv

from autonomous_parking.environments import RobustParkingEnv
from autonomous_parking.utils.config import load_config

ALGORITHMS = {"ppo": PPO, "sac": SAC, "ddpg": DDPG}
RUN_FILE = "run.yaml"
MODEL_FILE = "model.zip"


def git_commit() -> str | None:
    """Hash of the checked-out commit, ending in ``-dirty`` if there are uncommitted changes."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")
    except OSError, subprocess.CalledProcessError:
        return None


class Curriculum(BaseCallback):
    """Overrides environment keys stage by stage until each stage's ``until`` fraction of
    training, then restores the environment config. Changes apply from the next episode."""

    def __init__(
        self, stages: list[dict[str, Any]], environment: dict[str, Any], timesteps: int
    ) -> None:
        super().__init__()
        self.stages, self.environment, self.timesteps = stages, environment, timesteps
        self.stage = 0

    def _on_step(self) -> bool:
        progress = self.num_timesteps / self.timesteps
        stage = next((i for i, s in enumerate(self.stages) if progress < s["until"]), None)
        if stage != self.stage:
            self.stage = stage
            self.training_env.env_method(
                "configure", stage_config(self.stages, stage, self.environment)
            )
        return True


def stage_config(
    stages: list[dict[str, Any]], stage: int | None, environment: dict[str, Any]
) -> dict[str, Any]:
    """The keys any stage overrides, as set in ``stage``; ``None`` gives the environment's own."""
    keys = {key for s in stages for key in s if key != "until"}
    values = environment if stage is None else environment | stages[stage]
    return {key: values[key] for key in keys}


def train(
    algo: str,
    seed: int,
    *,
    env_config: Path = Path("configs/environment.yaml"),
    algo_config: Path | None = None,
    timesteps: int | None = None,
    results: Path = Path("results"),
    name: str | None = None,
    overrides: dict[str, Any] | None = None,
    curriculum: Path | None = None,
) -> Path:
    """Train one model and return its run directory."""
    overrides = overrides or {}
    environment = load_config(env_config)
    # HighwayEnv accepts any key, so a typo would otherwise train on the unchanged environment.
    if unknown := sorted(overrides.keys() - environment.keys()):
        raise ValueError(f"not in {env_config}: {', '.join(unknown)}")
    environment |= overrides
    settings: dict[str, Any] = load_config(algo_config or Path("configs") / f"{algo}.yaml")
    stages = load_config(curriculum)["stages"] if curriculum else []
    timesteps = timesteps or settings["total_timesteps"]
    name = name or f"{algo}-seed{seed}"
    run_dir = results / "models" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    run = {
        "algorithm": algo,
        "seed": seed,
        "commit": git_commit(),
        "total_timesteps": timesteps,
        "environment": environment,
        "algorithm_config": settings,
    }
    if stages:
        run["curriculum"] = stages
    (run_dir / RUN_FILE).write_text(yaml.safe_dump(run, sort_keys=False), encoding="utf-8")

    n_envs = settings.get("n_envs", 1)
    env = make_vec_env(
        RobustParkingEnv,
        n_envs=n_envs,
        seed=seed,
        env_kwargs={
            "config": environment | (stage_config(stages, 0, environment) if stages else {})
        },
        monitor_dir=str(run_dir),
        monitor_kwargs={"info_keywords": ("is_success", "crashed")},
        vec_env_cls=SubprocVecEnv if n_envs > 1 else None,
    )
    kwargs = dict(settings.get("hyperparameters", {}))
    if "action_noise_std" in settings:
        size = env.action_space.shape[0]
        kwargs["action_noise"] = NormalActionNoise(
            np.zeros(size), np.full(size, float(settings["action_noise_std"]))
        )
    if "her" in settings:
        # copy_info_dict hands info["crashed"] to compute_reward when goals are relabelled.
        kwargs["replay_buffer_class"] = HerReplayBuffer
        kwargs["replay_buffer_kwargs"] = {"copy_info_dict": True, **settings["her"]}
    model = ALGORITHMS[algo](
        settings["policy"],
        env,
        seed=seed,
        tensorboard_log=str(results / "logs"),
        verbose=1,
        **kwargs,
    )
    callback = Curriculum(stages, environment, timesteps) if stages else None
    model.learn(timesteps, callback=callback, tb_log_name=name)
    model.save(run_dir / MODEL_FILE)
    env.close()
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--algo", choices=ALGORITHMS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--env-config", type=Path, default=Path("configs/environment.yaml"))
    parser.add_argument("--algo-config", type=Path, help="default: configs/<algo>.yaml")
    parser.add_argument("--timesteps", type=int, help="overrides total_timesteps")
    parser.add_argument("--name", help="run name (default: <algo>-seed<seed>)")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override an environment config key (YAML value)",
    )
    parser.add_argument("--curriculum", type=Path, help="e.g. configs/curriculum.yaml")
    args = parser.parse_args()
    overrides = {
        key: yaml.safe_load(value) for key, value in (item.split("=", 1) for item in args.set)
    }
    run_dir = train(
        args.algo,
        args.seed,
        env_config=args.env_config,
        algo_config=args.algo_config,
        timesteps=args.timesteps,
        results=args.results,
        name=args.name,
        overrides=overrides,
        curriculum=args.curriculum,
    )
    print(f"Saved run to {run_dir}")


if __name__ == "__main__":
    main()
