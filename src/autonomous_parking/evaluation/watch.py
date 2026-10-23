"""Watch a trained run park: ``uv run poe watch --run results/models/ppo-seed0``.

Plays the saved model deterministically in a window, one episode per test seed, on the
environment config it was trained with, and prints each episode's outcome. With ``--gif`` it
draws off-screen instead and saves every episode as ``<output>/<run>-seed<seed>.gif``.
"""

import argparse
from pathlib import Path

from gymnasium.wrappers import RenderCollection
from PIL import Image

from autonomous_parking.environments import RobustParkingEnv
from autonomous_parking.environments.seeds import TEST_SEEDS
from autonomous_parking.evaluation.evaluate import run_episode
from autonomous_parking.training.train import ALGORITHMS, MODEL_FILE, RUN_FILE
from autonomous_parking.utils.config import load_config


def save_gif(frames: list, path: Path, fps: float) -> None:
    images = [Image.fromarray(frame) for frame in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=1000 / fps, loop=0)


def watch(run_dir: Path, seeds: list[int], gif_dir: Path | None = None) -> list[dict]:
    """Play the saved model once per seed and return each episode's metrics."""
    run = load_config(run_dir / RUN_FILE)
    config = run["environment"] | {"real_time_rendering": gif_dir is None}
    env = RobustParkingEnv(config, render_mode="human" if gif_dir is None else "rgb_array")
    if gif_dir is not None:
        gif_dir.mkdir(parents=True, exist_ok=True)
        env = RenderCollection(env)
    episodes = []
    try:
        # A model trained with HerReplayBuffer can only be rebuilt with an environment.
        model = ALGORITHMS[run["algorithm"]].load(run_dir / MODEL_FILE, env=env, device="cpu")
        for seed in seeds:
            episode = run_episode(env, model, seed)
            outcome = next(key for key in ("success", "collision", "timeout") if episode[key])
            print(
                f"seed {seed}: {outcome:<9} {episode['episode_length_steps']:>3} steps, "
                f"position error {episode['final_position_error_m']:5.2f} m, "
                f"heading error {episode['final_heading_error_deg']:5.1f} deg"
            )
            if gif_dir is not None:
                path = gif_dir / f"{run_dir.name}-seed{seed}.gif"
                save_gif(env.render(), path, config["policy_frequency"])
                print(f"  saved {path}")
            episodes.append(episode)
    finally:
        env.close()
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="run directory from poe train")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--first-seed", type=int, default=TEST_SEEDS.start)
    parser.add_argument("--gif", action="store_true", help="save GIFs instead of opening a window")
    parser.add_argument("--output", type=Path, default=Path("results/videos"), help="GIF folder")
    args = parser.parse_args()
    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    watch(args.run, seeds, args.output if args.gif else None)


if __name__ == "__main__":
    main()
