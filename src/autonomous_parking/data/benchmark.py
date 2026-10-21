"""Shared scenarios and a single rollout path for humans and policies."""

import platform
import subprocess
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pygame

from autonomous_parking.data.demonstrations import EpisodeWriter, create_session
from autonomous_parking.environments.demonstration_env import DemonstrationParkingEnv
from autonomous_parking.utils.config import load_config


def load_benchmark(path: Path, level: str = "all", seed_offset: int = 0) -> tuple[dict, list[dict]]:
    benchmark = load_config(path)
    if (
        benchmark.get("schema_version") != 1
        or not isinstance(benchmark.get("scenarios"), list)
        or not isinstance(benchmark.get("base_environment"), str)
        or not isinstance(benchmark.get("collection", {}), dict)
    ):
        raise ValueError("benchmark requires schema_version: 1 and a scenario list")
    config = load_config(path.parent / benchmark["base_environment"])
    config["collection"] = benchmark.get("collection", {})
    scenarios, ids = [], set()
    for source in benchmark["scenarios"]:
        if (
            not isinstance(source, dict)
            or not {"id", "level", "seed", "parked"} <= set(source)
            or set(source) - {"id", "level", "seed", "parked", "duration", "start"}
        ):
            raise ValueError("invalid scenario fields")
        if not isinstance(source.get("id"), str) or not source["id"] or source["id"] in ids:
            raise ValueError("scenario ids must be nonempty and unique")
        ids.add(source["id"])
        if not isinstance(source.get("level"), str) or not source["level"]:
            raise ValueError("scenario level must be a nonempty string")
        seed = source.get("seed")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed + seed_offset < 0:
            raise ValueError("scenario seed must be a nonnegative integer")
        if (
            not isinstance(source["parked"], int)
            or isinstance(source["parked"], bool)
            or not 0 <= source["parked"] <= 26
        ):
            raise ValueError("scenario parked must be an integer between 0 and 26")
        if level != "all" and source["level"] != level:
            continue
        case = {**source, "seed": seed + seed_offset}
        if seed_offset:
            case["id"] += f"@seed-{case['seed']}"
        scenarios.append(case)
    if not scenarios:
        raise ValueError("no scenarios match the selected level")
    return config, scenarios


def case_config(base: dict, case: dict, interactive: bool = False) -> dict:
    config = deepcopy(base)
    config.update(
        vehicles_count=case["parked"],
        duration=case.get("duration", config["duration"]),
        collection_start=case.get("start"),
        manual_control=False,
        real_time_rendering=interactive,
    )
    return config


def provenance() -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], capture_output=True, text=True, check=False
            ).stdout.strip()
        )
    except OSError:
        commit, dirty = "unavailable", True
    return {
        "git_commit": commit or "unavailable",
        "git_dirty": dirty,
        "python": platform.python_version(),
        "package_versions": {
            name: version(name)
            for name in ("gymnasium", "highway-env", "numpy", "torch", "pygame-ce")
        },
    }


class KeyboardController:
    """Events update key state; only the next policy boundary applies an action."""

    def __init__(self) -> None:
        self.pressed: set[int] = set()
        self.command: str | None = None

    def process_event(self, event: Any) -> None:
        if event.type == pygame.QUIT:
            self.command = "window_close"
        elif event.type == pygame.WINDOWFOCUSLOST:
            self.pressed.clear()
        elif event.type == pygame.KEYDOWN:
            self.pressed.add(event.key)
            command = {pygame.K_ESCAPE: "quit", pygame.K_r: "reset", pygame.K_n: "skip"}.get(
                event.key
            )
            if command and self.command not in {"quit", "window_close"}:
                self.command = command
        elif event.type == pygame.KEYUP:
            self.pressed.discard(event.key)

    def action(self) -> np.ndarray:
        return np.array(
            [
                0.7 * ((pygame.K_UP in self.pressed) - (pygame.K_DOWN in self.pressed)),
                0.7 * ((pygame.K_RIGHT in self.pressed) - (pygame.K_LEFT in self.pressed)),
            ],
            dtype=np.float32,
        )

    def attach(self, env: DemonstrationParkingEnv, label: str) -> None:
        env.render()
        viewer = env.viewer
        # Keep the HUD outside the road view so it cannot hide a top-row goal.
        hud_y = env.config["screen_height"]
        viewer.screen = pygame.display.set_mode((env.config["screen_width"], hud_y + 60))

        def handle_events() -> None:
            for event in pygame.event.get():
                self.process_event(event)
            # Deliberately do not call HighwayEnv's EventHandler: it would change
            # vehicle controls between physics frames inside a recorded step.
            font = pygame.font.Font(None, 20)
            lines = [
                label,
                "Arrows: drive | R: retry | N: next | Esc: save and quit",
                f"speed {env.vehicle.speed:+.2f} m/s | held parked {env.parked_seconds:.1f} s",
            ]
            pygame.draw.rect(viewer.screen, (20, 20, 20), (0, hud_y, viewer.screen.get_width(), 60))
            for index, text in enumerate(lines):
                viewer.screen.blit(
                    font.render(text, True, (255, 255, 255)), (5, hud_y + 2 + 19 * index)
                )
            pygame.display.flip()

        viewer.handle_events = handle_events
        pygame.display.set_caption("Parking demonstrations — " + label)
        handle_events()


def run_session(
    base: dict,
    scenarios: list[dict],
    output: Path,
    *,
    participant: str,
    controller: str = "keyboard",
    episodes: int | None = None,
    max_steps: int | None = None,
    policy=None,
    allow_seen: bool = False,
) -> Path:
    if not participant.strip():
        raise ValueError("participant must be a nonempty alias")
    if not scenarios:
        raise ValueError("at least one scenario is required")
    if controller not in {"keyboard", "random", "scripted", "bc"}:
        raise ValueError("unknown controller")
    if (episodes is not None and episodes <= 0) or (max_steps is not None and max_steps <= 0):
        raise ValueError("episodes and max_steps must be positive")
    if controller == "bc" and policy is None:
        raise ValueError("bc evaluation requires a policy")
    for case in scenarios:
        probe = DemonstrationParkingEnv(case_config(base, case))
        try:
            if controller == "bc":
                from autonomous_parking.agents.bc.policy import observation_contract
                from autonomous_parking.data.demonstrations import scenario_hash

                if observation_contract(probe.config) != policy.metadata["contract"]:
                    raise ValueError(
                        "evaluation observation/control contract differs from training"
                    )
                seen = policy.metadata["train_scenarios"] + policy.metadata["validation_scenarios"]
                if not allow_seen and scenario_hash(probe.config, case["seed"]) in seen:
                    raise ValueError(
                        "evaluation includes training/validation scenarios; use new seeds"
                    )
        finally:
            probe.close()
    metadata = {
        "participant": participant,
        "controller": controller,
        "base_config": base,
        "scenarios": scenarios,
        "evaluation_allows_seen": allow_seen,
        **provenance(),
    }
    if policy is not None:
        metadata["policy_metadata"] = policy.metadata
    session = create_session(output, metadata)
    print(f"Session: {session}")
    case_index, attempt = 0, 0
    count = episodes or len(scenarios)
    while case_index < count:
        case = scenarios[case_index % len(scenarios)]
        env = DemonstrationParkingEnv(
            case_config(base, case, controller == "keyboard"),
            render_mode="human" if controller == "keyboard" else None,
        )
        writer = None
        keyboard = KeyboardController()
        try:
            observation, _ = env.reset(seed=case["seed"])
            env.action_space.seed(case["seed"])
            writer = EpisodeWriter(
                session / f"episode-{attempt:05d}.jsonl",
                env,
                observation,
                {
                    "participant": participant,
                    "controller": controller,
                    "scenario_id": case["id"],
                    "level": case["level"],
                    "seed": case["seed"],
                    **provenance(),
                },
            )
            attempt += 1
            if controller == "keyboard":
                keyboard.attach(env, f"{participant} | {case['id']} | seed {case['seed']}")
            while True:
                if keyboard.command:
                    break
                if controller == "keyboard":
                    action = keyboard.action()
                elif controller == "random":
                    action = env.action_space.sample()
                elif controller == "bc":
                    action = policy.predict(observation)
                else:
                    action = np.zeros(2, dtype=np.float32)  # Explicit synthetic idle controller.
                result = env.step(action)
                writer.record(action, result)
                observation = result[0]
                if result[2] or result[3]:
                    break
                if max_steps is not None and writer.steps >= max_steps:
                    keyboard.command = "max_steps"
                    break
            writer.finish(keyboard.command)
            print(
                f"  {case['id']}: {writer.steps} steps; "
                f"{writer.terminal_reason or keyboard.command}"
            )
            if keyboard.command in {"quit", "window_close"}:
                break
            if keyboard.command != "reset":
                case_index += 1
        finally:
            if writer is not None and not writer.closed:
                writer.finish("interrupted")
            env.close()
    return session
