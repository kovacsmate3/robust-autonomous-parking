"""Incremental, replayable JSONL episodes and pickle-free transition export."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from autonomous_parking.environments.demonstration_env import DemonstrationParkingEnv

SCHEMA_VERSION = 1
VISUAL_KEYS = {
    "real_time_rendering",
    "offscreen_rendering",
    "screen_width",
    "screen_height",
    "scaling",
    "centering_position",
    "render_agent",
    "show_trajectories",
}
ABORT_REASONS = {"reset", "skip", "quit", "window_close", "max_steps", "interrupted"}


def json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def task_hash(config: dict) -> str:
    task = {key: value for key, value in config.items() if key not in VISUAL_KEYS}
    content = json.dumps(json_value(task), sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(content).hexdigest()


def scenario_hash(config: dict, seed: int) -> str:
    return hashlib.sha256(f"{task_hash(config)}:{seed}".encode()).hexdigest()


def observation_layout(observation: dict) -> list[dict]:
    if not isinstance(observation, dict) or not observation:
        raise ValueError("observation must be a nonempty mapping")
    layout = []
    for key in sorted(observation):
        array = np.asarray(observation[key], dtype=np.float64)
        if array.ndim != 1 or not array.size or not np.isfinite(array).all():
            raise ValueError(f"invalid observation field {key}")
        layout.append({"key": key, "size": array.size})
    return layout


def flatten_observation(observation: dict, layout: list[dict]) -> np.ndarray:
    if observation_layout(observation) != layout:
        raise ValueError("observation schema changed")
    return np.concatenate([observation[item["key"]] for item in layout]).astype(np.float32)


def pose(env: DemonstrationParkingEnv) -> list[float]:
    return [*env.vehicle.position.tolist(), float(env.vehicle.heading), float(env.vehicle.speed)]


def validate_header(header: dict) -> None:
    required = {
        "participant",
        "controller",
        "scenario_id",
        "level",
        "seed",
        "config",
        "observation",
        "layout",
        "pose",
        "goal",
    }
    if not required <= header.keys():
        raise ValueError("episode metadata is missing required fields")
    if any(
        not isinstance(header[key], str) or not header[key].strip()
        for key in ("participant", "controller", "scenario_id", "level")
    ):
        raise ValueError("episode labels must be nonempty strings")
    if (
        not isinstance(header["seed"], int)
        or isinstance(header["seed"], bool)
        or header["seed"] < 0
    ):
        raise ValueError("episode seed must be a nonnegative integer")
    if not isinstance(header["config"], dict) or header["config"].get("policy_frequency", 0) <= 0:
        raise ValueError("episode configuration must include a positive policy frequency")
    for key, size in (("pose", 4), ("goal", 3)):
        values = np.asarray(header[key], dtype=float)
        if values.shape != (size,) or not np.isfinite(values).all():
            raise ValueError(f"invalid episode {key}")


def outcome(terminated: bool, truncated: bool, info: dict) -> str | None:
    if terminated and info["crashed"]:
        return "crash"
    if terminated and info["is_success"]:
        return "success"
    if truncated:
        return "timeout"
    if terminated:
        raise ValueError("terminated episode has neither crash nor success")
    return None


def create_session(output: Path, metadata: dict) -> Path:
    directory = output / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        **metadata,
    }
    (directory / "session.json").write_text(
        json.dumps(json_value(manifest), indent=2, allow_nan=False), encoding="utf-8"
    )
    return directory


class EpisodeWriter:
    """Flush each complete transition; an interrupted file remains analyzable."""

    def __init__(self, path: Path, env: DemonstrationParkingEnv, observation: dict, metadata: dict):
        if env.config["manual_control"]:
            raise ValueError("recording requires explicit step actions")
        self.path = path
        self.env = env
        self.observation = json_value(observation)
        self.layout = observation_layout(observation)
        self.steps = 0
        self.terminal_reason = None
        self.closed = False
        header = {
            **metadata,
            "kind": "start",
            "schema_version": SCHEMA_VERSION,
            "config": env.config,
            "layout": self.layout,
            "observation": observation,
            "pose": pose(env),
            "goal": [*env.vehicle.goal.position.tolist(), float(env.vehicle.goal.heading)],
            "scene": [
                {
                    "position": obj.position,
                    "heading": obj.heading,
                    "length": obj.LENGTH,
                    "width": obj.WIDTH,
                }
                for obj in env.road.vehicles + env.road.objects
                if obj is not env.vehicle and obj.solid
            ],
        }
        validate_header(header)
        self.file = path.open("x", encoding="utf-8")
        try:
            self.write(header)
        except Exception:
            self.file.close()
            raise

    def write(self, record: dict) -> None:
        self.file.write(json.dumps(json_value(record), allow_nan=False) + "\n")
        self.file.flush()

    def record(self, action: np.ndarray, result: tuple) -> None:
        if self.closed or self.terminal_reason:
            raise ValueError("cannot append after episode completion")
        observation, reward, terminated, truncated, info = result
        action = np.asarray(action, dtype=np.float32)
        if action not in self.env.action_space:
            raise ValueError("recorded action is outside the action space")
        if not np.array_equal(action, self.env.action_type.last_action):
            raise ValueError("recorded action differs from the applied control")
        flatten_observation(observation, self.layout)
        self.terminal_reason = outcome(terminated, truncated, info)
        self.write(
            {
                "kind": "step",
                "index": self.steps,
                "observation": self.observation,
                "action": action,
                "next_observation": observation,
                "reward": float(reward),
                "terminated": terminated,
                "truncated": truncated,
                "info": info,
                "pose": pose(self.env),
            }
        )
        self.observation = json_value(observation)
        self.steps += 1

    def finish(self, reason: str | None = None) -> None:
        if self.closed:
            return
        reason = self.terminal_reason or reason or "interrupted"
        if reason not in ABORT_REASONS | {"success", "crash", "timeout"}:
            raise ValueError("unknown episode outcome")
        if not self.terminal_reason and reason not in ABORT_REASONS:
            raise ValueError("a nonterminal episode cannot be labeled successful")
        self.write({"kind": "end", "reason": reason, "steps": self.steps})
        self.file.close()
        self.closed = True


def load_episode(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    records = []
    for index, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            if index == len(lines) - 1 and not line.endswith("\n"):
                break  # An interrupted final write, not a valid transition.
            raise ValueError(f"{path}: invalid JSON at line {index + 1}") from error
    if not records or not isinstance(records[0], dict) or records[0].get("kind") != "start":
        raise ValueError(f"{path}: missing episode header")
    header = records[0]
    if header.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported episode schema")
    validate_header(header)
    layout = observation_layout(header["observation"])
    if header["layout"] != layout:
        raise ValueError(f"{path}: inconsistent observation layout")
    observation, steps, end, terminal = header["observation"], [], None, None
    for record in records[1:]:
        if not isinstance(record, dict):
            raise ValueError(f"{path}: a record must be a mapping")
        if end is not None:
            raise ValueError(f"{path}: data after episode footer")
        if record.get("kind") == "end":
            end = record
            continue
        if record.get("kind") != "step" or terminal or record.get("index") != len(steps):
            raise ValueError(f"{path}: invalid transition sequence")
        required = {
            "observation",
            "next_observation",
            "action",
            "reward",
            "pose",
            "terminated",
            "truncated",
            "info",
        }
        if not required <= record.keys() or not isinstance(record["observation"], dict):
            raise ValueError(f"{path}: missing transition fields")
        for key in observation:
            if not np.array_equal(observation[key], record["observation"].get(key)):
                raise ValueError(f"{path}: discontinuous observations")
        flatten_observation(record["observation"], layout)
        flatten_observation(record["next_observation"], layout)
        action = np.asarray(record["action"], dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all() or np.any(abs(action) > 1):
            raise ValueError(f"{path}: invalid action")
        if not np.isfinite(record["reward"]) or not np.isfinite(record["pose"]).all():
            raise ValueError(f"{path}: nonfinite transition")
        if len(record["pose"]) != 4 or not all(
            isinstance(record[key], bool) for key in ("terminated", "truncated")
        ):
            raise ValueError(f"{path}: invalid transition flags or pose")
        info = record["info"]
        if not isinstance(info, dict) or not all(
            isinstance(info.get(k), bool) for k in ("is_success", "crashed")
        ):
            raise ValueError(f"{path}: invalid transition outcome flags")
        if not np.array_equal(info.get("action"), action):
            raise ValueError(f"{path}: action differs from recorded environment info")
        terminal = outcome(record["terminated"], record["truncated"], record["info"])
        steps.append(record)
        observation = record["next_observation"]
    if end is not None:
        if end.get("steps") != len(steps) or end.get("reason") not in ABORT_REASONS | {
            "success",
            "crash",
            "timeout",
        }:
            raise ValueError(f"{path}: invalid episode footer")
        if terminal and end["reason"] != terminal:
            raise ValueError(f"{path}: outcome disagrees with environment")
        if not terminal and end["reason"] not in ABORT_REASONS:
            raise ValueError(f"{path}: false terminal outcome")
    return {
        "path": str(path),
        "header": header,
        "steps": steps,
        "reason": end["reason"] if end else "interrupted",
        "complete": end is not None,
    }


def load_episodes(paths: list[Path]) -> list[dict]:
    files = set()
    for path in paths:
        if path.is_file():
            files.add(path.resolve())
        elif path.is_dir():
            files.update(p.resolve() for p in path.rglob("episode-*.jsonl"))
        else:
            raise ValueError(f"dataset path does not exist: {path}")
    if not files:
        raise ValueError("no recorded episodes found")
    return [load_episode(path) for path in sorted(files)]


def export_transitions(episodes: list[dict], output: Path) -> None:
    nonempty = [episode for episode in episodes if episode["steps"]]
    if not nonempty:
        raise ValueError("no transitions to export")
    layout = nonempty[0]["header"]["layout"]
    if any(episode["header"]["layout"] != layout for episode in nonempty):
        raise ValueError("cannot combine different observation layouts")
    rows = [(episode, step) for episode in nonempty for step in episode["steps"]]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as file:
        np.savez_compressed(
            file,
            observations=np.stack([flatten_observation(s["observation"], layout) for _, s in rows]),
            next_observations=np.stack(
                [flatten_observation(s["next_observation"], layout) for _, s in rows]
            ),
            actions=np.asarray([s["action"] for _, s in rows], dtype=np.float32),
            rewards=np.asarray([s["reward"] for _, s in rows], dtype=np.float64),
            terminated=np.asarray([s["terminated"] for _, s in rows], dtype=bool),
            truncated=np.asarray([s["truncated"] for _, s in rows], dtype=bool),
            episode_ids=np.asarray([e["path"] for e, _ in rows]),
            scenario_ids=np.asarray(
                [scenario_hash(e["header"]["config"], e["header"]["seed"]) for e, _ in rows]
            ),
            outcomes=np.asarray([e["reason"] for e, _ in rows]),
            controllers=np.asarray([e["header"]["controller"] for e, _ in rows]),
            episode_complete=np.asarray([e["complete"] for e, _ in rows]),
            metadata=np.asarray(
                json.dumps(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "layout": layout,
                        "episodes": [
                            {
                                "episode_id": e["path"],
                                "header": e["header"],
                                "outcome": e["reason"],
                                "complete": e["complete"],
                            }
                            for e in nonempty
                        ],
                    }
                )
            ),
        )


def replay_episode(episode: dict, atol: float = 1e-8) -> int:
    header = episode["header"]
    env = DemonstrationParkingEnv(header["config"])
    try:
        observation, _ = env.reset(seed=header["seed"])
        for key in observation:
            np.testing.assert_allclose(
                observation[key], header["observation"][key], atol=atol, rtol=0
            )
        for step in episode["steps"]:
            observation, reward, terminated, truncated, _ = env.step(
                np.asarray(step["action"], dtype=np.float32)
            )
            for key in observation:
                np.testing.assert_allclose(
                    observation[key], step["next_observation"][key], atol=atol, rtol=0
                )
            np.testing.assert_allclose(pose(env), step["pose"], atol=atol, rtol=0)
            np.testing.assert_allclose(reward, step["reward"], atol=atol, rtol=0)
            if (terminated, truncated) != (step["terminated"], step["truncated"]):
                raise ValueError("replay termination mismatch")
        return len(episode["steps"])
    finally:
        env.close()
