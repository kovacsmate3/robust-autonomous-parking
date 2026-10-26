"""Visual check of the parking simulation in a window (render_mode="human").

Keyboard mode (default):

    uv run python scripts/inspect_parking_env.py

    Up / Down      accelerate / brake, then reverse
    Left / Right   steer
    R              reset the episode
    Esc            quit (closing the window works too)

Scripted demo:

    uv run python scripts/inspect_parking_env.py --demo

    Drives a fixed manoeuvre sequence through env.step(), the same path an agent
    uses, and reports whether the car moved forward, turned, stopped and
    reversed as expected. Exits by itself.

Add --parked 10 to either mode to fill ten spots with parked vehicles, and --trees 5 to plant
five trees in the lot.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pygame

from autonomous_parking.environments import RobustParkingEnv
from autonomous_parking.utils.config import load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "environment.yaml"

KEYS_HELP = """Keys (click the window first):
  Up / Down      accelerate / brake, then reverse
  Left / Right   steer
  R              reset the episode
  Esc            quit"""

type Phase = tuple[str, tuple[float, float], int]

# (name, [acceleration, steering] action, number of policy steps at 5 Hz)
DEMO_PHASES: tuple[Phase, ...] = (
    ("accelerate forward", (0.4, 0.0), 5),
    ("steer right", (0.0, 0.8), 8),
    ("steer left", (0.0, -0.8), 8),
    ("brake to a stop", (-0.4, 0.0), 5),
    ("reverse", (-0.4, 0.0), 5),
    ("reverse while steering right", (0.0, 0.8), 8),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demo", action="store_true", help="run the scripted manoeuvres")
    parser.add_argument("--episodes", type=int, default=2, help="demo episodes (default: 2)")
    parser.add_argument("--parked", type=int, default=0, help="number of parked vehicles")
    parser.add_argument("--trees", type=int, default=0, help="number of trees in the lot")
    parser.add_argument("--seed", type=int, default=42, help="seed of the first episode")
    parser.add_argument("--max-steps", type=int, help="keyboard mode: quit after this many steps")
    return parser.parse_args()


def make_env(parked: int, trees: int, manual_control: bool) -> RobustParkingEnv:
    config = load_config(CONFIG_PATH)
    config["vehicles_count"] = parked
    config["trees_count"] = trees
    config["real_time_rendering"] = True  # pace the window at simulation speed
    # With manual_control, HighwayEnv maps the arrow keys to continuous actions
    # and ignores the action passed to step().
    config["manual_control"] = manual_control
    return RobustParkingEnv(config, render_mode="human")


def describe_start(env: RobustParkingEnv, episode: int) -> None:
    heading = np.rad2deg(env.vehicle.heading) % 360
    goal_x, goal_y = env.vehicle.goal.position
    print(
        f"\nEpisode {episode}: heading {heading:5.1f} deg, goal at ({goal_x:+.1f}, {goal_y:+.1f}) m"
    )


def outcome(info: dict, terminated: bool) -> str:
    if info["is_success"]:
        return "parked successfully"
    if info["crashed"]:
        return "crashed"
    return "terminated" if terminated else "time limit reached"


def drive_with_keyboard(env: RobustParkingEnv, seed: int, max_steps: int | None) -> None:
    print(KEYS_HELP)
    env.reset(seed=seed)
    episode = 1
    describe_start(env, episode)

    idle = np.zeros(2, dtype=np.float32)  # ignored: the keys set the action
    reset_was_pressed = False
    steps = 0
    while max_steps is None or steps < max_steps:
        _, _, terminated, truncated, info = env.step(idle)
        steps += 1
        if env.done:  # the window was closed
            break

        keys = pygame.key.get_pressed()
        if keys[pygame.K_ESCAPE]:
            break
        reset_pressed = bool(keys[pygame.K_r])
        reset_requested = reset_pressed and not reset_was_pressed
        reset_was_pressed = reset_pressed

        acceleration, steering = env.action_type.last_action
        print(
            f"\r  speed {env.vehicle.speed:+5.1f} m/s   "
            f"action [{acceleration:+.1f}, {steering:+.1f}]   ",
            end="",
            flush=True,
        )
        if terminated or truncated or reset_requested:
            reason = outcome(info, terminated) if terminated or truncated else "reset by R"
            print(f"\n  episode {episode} ended: {reason}")
            env.reset()
            episode += 1
            describe_start(env, episode)
    print()


def run_phase(env: RobustParkingEnv, phase: Phase) -> bool | None:
    """Run one demo phase. Return whether the car behaved as expected, or None if cut short."""
    name, action, steps = phase
    start_heading = env.vehicle.heading
    for _ in range(steps):
        _, _, terminated, truncated, info = env.step(np.array(action, dtype=np.float32))
        if env.done:
            return None
        if terminated or truncated:
            print(f"  {name:<30} cut short: {outcome(info, terminated)}")
            return None

    speed = env.vehicle.speed
    turned = np.rad2deg(env.vehicle.heading - start_heading)
    expected = {
        "accelerate forward": speed > 0.5,
        "steer right": turned > 5,
        "steer left": turned < -5,
        "brake to a stop": abs(speed) < 0.3,
        "reverse": speed < -0.5,
        "reverse while steering right": speed < 0 and turned < -5,
    }[name]
    status = "ok" if expected else "UNEXPECTED"
    print(f"  {name:<30} speed {speed:+5.2f} m/s, turned {turned:+6.1f} deg   {status}")
    return expected


def run_demo(env: RobustParkingEnv, seed: int, episodes: int) -> list[bool | None]:
    """Run the scripted manoeuvres; return the result of every phase that was started."""
    # HighwayEnv applies arrow-key presses to the car even without manual_control,
    # so key events are dropped to keep the scripted run undisturbed.
    pygame.event.set_blocked((pygame.KEYDOWN, pygame.KEYUP))

    results: list[bool | None] = []
    for episode in range(1, episodes + 1):
        env.reset(seed=seed + episode - 1)
        describe_start(env, episode)
        for phase in DEMO_PHASES:
            result = run_phase(env, phase)
            if env.done:  # the window was closed
                return results
            results.append(result)
            if result is None:
                break
    return results


def main() -> None:
    args = parse_args()
    env = make_env(args.parked, args.trees, manual_control=not args.demo)
    try:
        if not args.demo:
            drive_with_keyboard(env, args.seed, args.max_steps)
            return

        results = run_demo(env, args.seed, args.episodes)
        if env.done:
            print("\nWindow closed before the demo finished.")
        elif False in results:
            sys.exit("\nDemo finished with unexpected vehicle behaviour.")
        elif None in results:
            print("\nDemo finished, but an episode ended early, so not every manoeuvre was shown.")
        else:
            print("\nDemo finished: forward, steering, braking, reverse and reset all worked.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
