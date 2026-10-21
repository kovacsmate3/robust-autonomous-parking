"""Input timing, session lifecycle and the real CLI collection-to-policy workflow."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pygame
import pytest
from test_recording import record_episode

from autonomous_parking.agents.bc.policy import train_bc
from autonomous_parking.data.benchmark import KeyboardController, load_benchmark, run_session
from autonomous_parking.data.demonstrations import load_episodes
from autonomous_parking.environments.demonstration_env import DemonstrationParkingEnv

ROOT = Path(__file__).resolve().parents[1]


def test_keys_are_sampled_at_policy_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    keyboard = KeyboardController()
    keyboard.process_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP))
    action = keyboard.action()
    keyboard.process_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN))
    assert keyboard.action()[0] == 0
    keyboard.process_event(pygame.event.Event(pygame.KEYUP, key=pygame.K_DOWN))
    env = DemonstrationParkingEnv()
    try:
        env.reset(seed=42)
        # A key pressed during intermediate rendering only affects the next step.
        monkeypatch.setattr(
            env,
            "_automatic_rendering",
            lambda: keyboard.process_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT)),
        )
        env.step(action)
        np.testing.assert_array_equal(env.action_type.last_action, [np.float32(0.7), 0])
        assert env.vehicle.action["steering"] == 0
        assert keyboard.action()[1] == np.float32(0.7)
        keyboard.process_event(pygame.event.Event(pygame.WINDOWFOCUSLOST))
        np.testing.assert_array_equal(keyboard.action(), [0, 0])
    finally:
        env.close()


def test_reset_skip_quit_are_saved_and_retry_same_scenario(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands = iter(["reset", "skip", "quit"])
    monkeypatch.setattr(
        KeyboardController,
        "attach",
        lambda self, env, label: setattr(self, "command", next(commands)),
    )
    monkeypatch.setattr(DemonstrationParkingEnv, "render", lambda self: None)
    base, cases = load_benchmark(ROOT / "configs/human_benchmark.yaml", "easy")
    session = run_session(base, cases, tmp_path, participant="test")
    episodes = load_episodes([session])
    assert [e["reason"] for e in episodes] == ["reset", "skip", "quit"]
    assert episodes[0]["header"]["scenario_id"] == episodes[1]["header"]["scenario_id"]
    assert episodes[2]["header"]["scenario_id"] != episodes[1]["header"]["scenario_id"]
    assert all(not e["steps"] for e in episodes)


def test_seen_evaluation_scenarios_are_rejected(tmp_path: Path) -> None:
    episodes = [
        record_episode(tmp_path / f"episode-{seed}.jsonl", seed=seed, success=True)
        for seed in (1, 2)
    ]
    policy, _ = train_bc(episodes, epochs=1, allow_synthetic=True)
    base = episodes[0]["header"]["config"]
    cases = [{"id": "same", "level": "easy", "parked": 0, "seed": 1, "start": [0, 0, 0]}]
    with pytest.raises(ValueError, match="training/validation"):
        run_session(
            base, cases, tmp_path / "evaluation", participant="bc", controller="bc", policy=policy
        )


def test_full_cli_workflow_and_invalid_arguments(tmp_path: Path) -> None:
    benchmark = tmp_path / "benchmark.yaml"
    benchmark.write_text(
        f"schema_version: 1\nbase_environment: '{(ROOT / 'configs/environment.yaml').as_posix()}'\n"
        "scenarios:\n"
        "  - {id: smoke-1, level: easy, seed: 1, parked: 0, start: [0, 0, 0]}\n"
        "  - {id: smoke-2, level: easy, seed: 2, parked: 0, start: [0, 0, 0]}\n"
        "  - {id: smoke-3, level: easy, seed: 3, parked: 0, start: [0, 0, 0]}\n",
        encoding="utf-8",
    )

    def run(script: str, *arguments: str, success: bool = True) -> subprocess.CompletedProcess:
        result = subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts" / script), *arguments],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert (result.returncode == 0) == success, result.stdout + result.stderr
        return result

    data = tmp_path / "demonstrations"
    run(
        "collect_demonstrations.py",
        "--participant",
        "synthetic-smoke",
        "--controller",
        "scripted",
        "--benchmark",
        str(benchmark),
        "--output",
        str(data),
    )
    assert all(e["reason"] == "success" for e in load_episodes([data]))
    report = tmp_path / "report"
    run(
        "analyze_demonstrations.py",
        "--data",
        str(data),
        "--output",
        str(report),
        "--replay",
        "--export",
        str(tmp_path / "dataset.npz"),
    )
    model = tmp_path / "bc.pt"
    run("train_bc.py", "--data", str(data), "--output", str(model), "--epochs", "1", success=False)
    run(
        "train_bc.py",
        "--data",
        str(data),
        "--output",
        str(model),
        "--epochs",
        "3",
        "--allow-synthetic",
    )
    evaluation = tmp_path / "evaluation"
    run(
        "evaluate_bc.py",
        "--model",
        str(model),
        "--benchmark",
        str(benchmark),
        "--output",
        str(evaluation),
        "--level",
        "easy",
        "--max-steps",
        "6",
    )
    assert len(load_episodes([evaluation])) == 3
    assert all(e["header"]["controller"] == "bc" for e in load_episodes([evaluation]))
    assert len(list(evaluation.rglob("baseline_comparison.png"))) == 1
    run(
        "evaluate_bc.py",
        "--model",
        str(model),
        "--benchmark",
        str(benchmark),
        "--seed-offset",
        "0",
        "--output",
        str(evaluation),
        success=False,
    )
    run(
        "collect_demonstrations.py",
        "--participant",
        "bad",
        "--episodes",
        "0",
        "--controller",
        "random",
        "--output",
        str(data),
        success=False,
    )
    with np.load(tmp_path / "dataset.npz", allow_pickle=False) as exported:
        assert json.loads(str(exported["metadata"]))["schema_version"] == 1
