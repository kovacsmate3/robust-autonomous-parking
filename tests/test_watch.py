"""Replaying a saved run into GIFs."""

from pathlib import Path

import pygame
import pytest
import yaml
from PIL import Image, ImageSequence
from stable_baselines3 import SAC, HerReplayBuffer

from autonomous_parking.environments import RobustParkingEnv
from autonomous_parking.evaluation.watch import watch
from autonomous_parking.training.train import MODEL_FILE, RUN_FILE
from autonomous_parking.utils.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_watch_saves_one_gif_per_episode_for_a_her_model(tmp_path: Path) -> None:
    environment = load_config(CONFIGS / "environment.yaml") | {"duration": 2}
    run_dir = tmp_path / "sac-her"
    run_dir.mkdir()
    run = {"algorithm": "sac", "environment": environment}
    (run_dir / RUN_FILE).write_text(yaml.safe_dump(run), encoding="utf-8")
    env = RobustParkingEnv(environment)
    SAC("MultiInputPolicy", env, replay_buffer_class=HerReplayBuffer).save(run_dir / MODEL_FILE)
    env.close()

    try:
        episodes = watch(run_dir, [5, 6], gif_dir=tmp_path / "videos")
    except pygame.error as error:
        pytest.skip(f"no video device available for rendering: {error}")

    for seed, episode in zip([5, 6], episodes, strict=True):
        gif = Image.open(tmp_path / "videos" / f"sac-her-seed{seed}.gif")
        assert gif.size == (600, 300)
        # Pillow merges identical frames, so check playback time: the reset frame plus one
        # frame per step, each lasting one 5 Hz policy step.
        duration = sum(frame.info["duration"] for frame in ImageSequence.Iterator(gif))
        assert duration == 200 * (episode["episode_length_steps"] + 1)
