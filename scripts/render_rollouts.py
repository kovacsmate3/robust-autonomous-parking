"""Render stable-protocol rollouts of a trained run as GIFs and trajectory CSVs (#30).

``uv run python scripts/render_rollouts.py --run results/models/ppo-3m-seed0 --label ppo-3m``

Unlike ``poe watch``, the episode does not end at the run's own success check. As in
``poe evaluate --termination stable`` it ends on a crash, on stable success (the strict pose
held for 5 policy steps) or at the 100 s limit, so a policy that drives through the spot is
seen driving through and one that stops is seen stopping. For every test seed the script
writes ``<label>-seed<seed>.gif`` (one frame per policy step, played at the policy frequency,
with a caption giving the time, the speed and the outcome) and ``<label>-seed<seed>.csv`` with
the car's pose and speed, the goal pose, the goal term and the crash flag per step plus the
first-touch and stable steps, so the key-frame strips (``scripts/make_keyframes.py``) and the
trajectory plots (``scripts/plot_deliverables.py``) can be rebuilt without the model.

``--set KEY=VALUE`` changes an environment key for the rollout only, as in ``poe evaluate``,
e.g. ``--set random_start=False`` to play a random-start model from the fixed start.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
import yaml
from highway_env.envs.common.graphics import EnvViewer
from PIL import Image, ImageDraw, ImageFont

from autonomous_parking.environments import RobustParkingEnv
from autonomous_parking.environments.seeds import TEST_SEEDS
from autonomous_parking.evaluation.evaluate import NEVER, run_episode
from autonomous_parking.training.train import ALGORITHMS, MODEL_FILE, RUN_FILE
from autonomous_parking.utils.config import load_config

COLUMNS = ("x", "y", "vx", "vy", "heading", "goal_x", "goal_y", "goal_heading", "crashed")
CAPTION_HEIGHT = 22
# The whole 70 m x 42 m lot in a 600 x 300 frame, so every frame shares one frame of reference.
CAMERA = {"screen_width": 600, "screen_height": 300, "scaling": 6.8}


def fix_camera(env: RobustParkingEnv) -> None:
    """Keep the viewer centred on the lot instead of following the car."""
    env.viewer = EnvViewer(env)
    env.viewer.observer_vehicle = SimpleNamespace(position=np.zeros(2))


class TrajectoryRecorder(gym.Wrapper):
    """Logs the car's pose, the goal pose and the crash flag after reset and after every step."""

    def __init__(self, env: RobustParkingEnv) -> None:
        super().__init__(env)
        self.rows: list[tuple] = []

    def reset(self, **kwargs: Any) -> tuple:
        observation, info = self.env.reset(**kwargs)
        self.rows = [self._row()]
        return observation, info

    def step(self, action: np.ndarray) -> tuple:
        result = self.env.step(action)
        self.rows.append(self._row())
        return result

    def _row(self) -> tuple:
        vehicle = self.env.unwrapped.vehicle
        return (
            *vehicle.position,
            *vehicle.velocity,
            vehicle.heading,
            *vehicle.goal.position,
            vehicle.goal.heading,
            bool(vehicle.crashed),
        )


def caption_font(size: int = 14) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def captioned(frame: np.ndarray, text: str, font: ImageFont.ImageFont) -> Image.Image:
    """The frame with a white caption bar above it."""
    image = Image.fromarray(frame)
    canvas = Image.new("RGB", (image.width, image.height + CAPTION_HEIGHT), "white")
    canvas.paste(image, (0, CAPTION_HEIGHT))
    ImageDraw.Draw(canvas).text((6, 4), text, fill="black", font=font)
    return canvas


def outcome(episode: dict[str, Any]) -> str:
    return next(key for key in ("success", "collision", "timeout") if episode[key])


def render(
    run_dir: Path,
    label: str,
    seeds: list[int],
    output: Path,
    overrides: dict[str, Any],
    follow: bool = False,
) -> list[dict[str, Any]]:
    """Play the saved model once per seed under the stable protocol; write a GIF and a CSV each."""
    run = load_config(run_dir / RUN_FILE)
    environment = run["environment"] | overrides
    parking = RobustParkingEnv(environment | NEVER | CAMERA, render_mode="rgb_array")
    if not follow:
        fix_camera(parking)
    env = gym.wrappers.RenderCollection(TrajectoryRecorder(parking))
    output.mkdir(parents=True, exist_ok=True)
    font = caption_font()
    frequency = environment["policy_frequency"]
    episodes = []
    try:
        # A model trained with HerReplayBuffer can only be rebuilt with an environment.
        model = ALGORITHMS[run["algorithm"]].load(run_dir / MODEL_FILE, env=env, device="cpu")
        for seed in seeds:
            episode = run_episode(
                env,
                model,
                seed,
                reverse_parking=environment.get("reverse_parking", False),
                threshold=environment.get("success_goal_reward", 0.12),
                stable=True,
            )
            frames = env.render()  # one per reset and step, same length as the trajectory
            trajectory = pd.DataFrame(env.env.rows, columns=COLUMNS)
            trajectory["step"] = range(len(trajectory))
            trajectory["speed"] = np.hypot(trajectory["vx"], trajectory["vy"])
            trajectory["first_touch_step"] = episode["first_touch_step"]
            trajectory["stable_step"] = episode["stable_step"]
            trajectory["outcome"] = outcome(episode)
            stem = output / f"{label}-seed{seed}"
            trajectory.to_csv(stem.with_suffix(".csv"), index=False)
            images = [
                captioned(
                    frame,
                    f"{label}   t = {step / frequency:4.1f} s   {speed:4.1f} m/s"
                    + (f"   {outcome(episode)}" if step == len(frames) - 1 else ""),
                    font,
                )
                for step, (frame, speed) in enumerate(zip(frames, trajectory["speed"], strict=True))
            ]
            images[0].save(
                stem.with_suffix(".gif"),
                save_all=True,
                append_images=images[1:],
                duration=1000 / frequency,
                loop=0,
            )
            print(
                f"{label} seed {seed}: {outcome(episode):<9} {len(frames) - 1:>3} steps, "
                f"first touch {episode['first_touch_step']}, stable {episode['stable_step']}"
            )
            episodes.append(episode | {"label": label})
    finally:
        env.close()
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="run directory from poe train")
    parser.add_argument("--label", help="file name prefix and caption (default: run directory)")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--first-seed", type=int, default=TEST_SEEDS.start)
    parser.add_argument("--output", type=Path, default=Path("deliverables/media/stable"))
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--follow", action="store_true", help="let the camera follow the car, as poe watch does"
    )
    args = parser.parse_args()
    overrides = {}
    for item in args.set:
        key, separator, value = item.partition("=")
        if not separator:
            parser.error(f"--set expects KEY=VALUE, got {item!r}")
        overrides[key] = yaml.safe_load(value)
    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    render(args.run, args.label or args.run.name, seeds, args.output, overrides, args.follow)


if __name__ == "__main__":
    main()
