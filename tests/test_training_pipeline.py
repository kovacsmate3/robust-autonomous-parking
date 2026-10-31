"""End-to-end test of the shared training and evaluation pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from autonomous_parking.environments import RobustParkingEnv
from autonomous_parking.evaluation.evaluate import NEVER, evaluate, run_episode
from autonomous_parking.training import train as training
from autonomous_parking.training.train import (
    MODEL_FILE,
    RUN_FILE,
    git_commit,
    replay_buffer_path,
    stage_config,
    train,
)
from autonomous_parking.utils.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
FAST = {
    "ppo": {"n_steps": 64, "batch_size": 32, "n_epochs": 2},
    "sac": {"buffer_size": 1000, "learning_starts": 50},
    "ddpg": {"buffer_size": 1000, "learning_starts": 50},
}


@pytest.mark.parametrize("algo", list(FAST))
def test_train_then_evaluate(algo: str, tmp_path: Path) -> None:
    # 4 s episodes (20 steps) keep training and evaluation fast.
    environment = load_config(CONFIGS / "environment.yaml") | {"duration": 4}
    settings = load_config(CONFIGS / f"{algo}.yaml")
    settings["hyperparameters"] |= FAST[algo]
    if algo == "ppo":
        settings["n_envs"] = 2  # also covers training on parallel environments
    env_config, algo_config = tmp_path / "environment.yaml", tmp_path / f"{algo}.yaml"
    env_config.write_text(yaml.safe_dump(environment, sort_keys=False), encoding="utf-8")
    algo_config.write_text(yaml.safe_dump(settings), encoding="utf-8")

    run_dir = train(
        algo,
        seed=3,
        env_config=env_config,
        algo_config=algo_config,
        timesteps=200,
        results=tmp_path,
        overrides={"success_reward": 5},
    )

    run = load_config(run_dir / RUN_FILE)
    assert (run["algorithm"], run["seed"]) == (algo, 3)
    assert run["environment"] == environment | {"success_reward": 5}
    assert run["algorithm_config"] == settings
    assert run["commit"]
    assert (run_dir / MODEL_FILE).exists()
    assert len(list(run_dir.glob("*.monitor.csv"))) == settings.get("n_envs", 1)
    (log_dir,) = (tmp_path / "logs").iterdir()
    events = EventAccumulator(str(log_dir))
    events.Reload()
    assert "rollout/success_rate" in events.Tags()["scalars"]

    summary = evaluate(run_dir, seeds=[100, 101])
    episodes = pd.read_csv(run_dir / "evaluation" / "episodes.csv")
    assert episodes["seed"].tolist() == [100, 101]
    assert episodes["episode_length_steps"].between(1, 20).all()
    assert (episodes[["final_position_error_m", "path_length_m"]] >= 0).all().all()
    assert episodes["final_heading_error_deg"].between(0, 180).all()
    assert (episodes[["success", "collision", "timeout"]].sum(axis=1) == 1).all()
    assert summary["episodes"] == 2
    rates = summary["success_rate"] + summary["collision_rate"] + summary["timeout_rate"]
    assert rates == pytest.approx(1)
    assert pd.read_csv(run_dir / "evaluation" / "summary.csv").shape == (1, len(summary))

    evaluate(run_dir, seeds=[100, 101], output=tmp_path / "again")
    pd.testing.assert_frame_equal(episodes, pd.read_csv(tmp_path / "again" / "episodes.csv"))

    # An override reaches the environment, gets its own directory and leaves the run unchanged.
    evaluate(run_dir, seeds=[100, 101], overrides={"duration": 1})
    shorter = run_dir / "evaluation-duration=1"
    assert pd.read_csv(shorter / "episodes.csv")["episode_length_steps"].le(5).all()
    assert pd.read_csv(shorter / "summary.csv")["duration"].tolist() == [1]
    pd.testing.assert_frame_equal(episodes, pd.read_csv(run_dir / "evaluation" / "episodes.csv"))
    assert load_config(run_dir / RUN_FILE) == run
    with pytest.raises(ValueError, match="vehicle_count"):
        evaluate(run_dir, seeds=[100], overrides={"vehicle_count": 10})

    evaluate(run_dir, seeds=[100], output=tmp_path / "short", overrides={"duration": 1})
    assert pd.read_csv(tmp_path / "short" / "episodes.csv")["episode_length_steps"].le(5).all()

    tuned = train(
        algo,
        seed=3,
        env_config=env_config,
        algo_config=algo_config,
        timesteps=200,
        results=tmp_path,
        name="tuned",
        init=run_dir,
        checkpoint_every=100,
    )
    assert load_config(tuned / RUN_FILE)["init"] == str(run_dir)
    assert "replay_buffer" not in load_config(tuned / RUN_FILE)
    checkpoints = sorted((tuned / "checkpoints").glob("rl_model_*_steps.zip"))
    assert checkpoints
    if algo == "ppo":
        return
    # Off-policy checkpoints carry their replay buffer, so a crashed run resumes its experience.
    assert replay_buffer_path(checkpoints[0]).exists()
    resumed = train(
        algo,
        seed=3,
        env_config=env_config,
        algo_config=algo_config,
        timesteps=50,
        results=tmp_path,
        name="resumed",
        init=checkpoints[0],
    )
    assert load_config(resumed / RUN_FILE)["replay_buffer"]["transitions"] > 0
    assert (resumed / MODEL_FILE).exists()


def test_git_commit_falls_back_to_the_packed_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The submission archive has no .git; scripts/build_deliverable.py writes COMMIT instead.
    def no_git(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(training.subprocess, "run", no_git)
    monkeypatch.setattr(training, "COMMIT_FILE", tmp_path / "COMMIT")
    assert git_commit() is None
    (tmp_path / "COMMIT").write_text("0123abcd\n", encoding="utf-8")
    assert git_commit() == "0123abcd"


def test_train_rejects_unknown_environment_keys(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="succes_reward"):
        train(
            "sac",
            seed=0,
            env_config=CONFIGS / "environment.yaml",
            overrides={"succes_reward": 5},
            results=tmp_path,
        )
    assert not (tmp_path / "models").exists()


def test_curriculum_overrides_keys_then_restores_the_environment(tmp_path: Path) -> None:
    environment = load_config(CONFIGS / "environment.yaml") | {"duration": 4, "trees_count": 5}
    stages = [{"until": 0.3, "trees_count": 0}, {"until": 0.6, "trees_count": 2}]
    assert stage_config(stages, 0, environment) == {"trees_count": 0}
    assert stage_config(stages, 1, environment) == {"trees_count": 2}
    assert stage_config(stages, None, environment) == {"trees_count": 5}

    env_config, curriculum = tmp_path / "environment.yaml", tmp_path / "curriculum.yaml"
    env_config.write_text(yaml.safe_dump(environment), encoding="utf-8")
    curriculum.write_text(yaml.safe_dump({"stages": stages}), encoding="utf-8")
    settings = load_config(CONFIGS / "ppo.yaml")
    settings["hyperparameters"] |= FAST["ppo"]
    settings["n_envs"] = 2  # the stage changes must reach the environments in other processes
    algo_config = tmp_path / "ppo.yaml"
    algo_config.write_text(yaml.safe_dump(settings), encoding="utf-8")

    run_dir = train(
        "ppo",
        seed=0,
        env_config=env_config,
        algo_config=algo_config,
        timesteps=128,
        results=tmp_path,
        curriculum=curriculum,
    )

    run = load_config(run_dir / RUN_FILE)
    assert run["curriculum"] == stages
    assert run["environment"] == environment  # evaluation runs on the final environment


def test_stable_termination_keeps_the_loose_verdict_and_the_trained_outputs(
    tmp_path: Path,
) -> None:
    environment = load_config(CONFIGS / "environment.yaml") | {"duration": 8}  # 40 steps
    settings = load_config(CONFIGS / "sac.yaml")
    settings["hyperparameters"] |= FAST["sac"]
    env_config, algo_config = tmp_path / "environment.yaml", tmp_path / "sac.yaml"
    env_config.write_text(yaml.safe_dump(environment, sort_keys=False), encoding="utf-8")
    algo_config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    run_dir = train(
        "sac",
        seed=0,
        env_config=env_config,
        algo_config=algo_config,
        timesteps=100,
        results=tmp_path,
    )
    seeds = [100, 101, 102, 103]

    evaluate(run_dir, seeds)
    trained = pd.read_csv(run_dir / "evaluation" / "episodes.csv")
    before = (run_dir / "evaluation" / "episodes.csv").read_bytes()
    summary = evaluate(run_dir, seeds, termination="stable")
    stable = pd.read_csv(run_dir / "evaluation-stable" / "episodes.csv")

    assert (run_dir / "evaluation" / "episodes.csv").read_bytes() == before
    # The loose verdict is judged at the first touch, whatever the rollout does afterwards.
    assert stable["success_loose"].tolist() == trained["success"].tolist()
    assert trained["success_loose"].tolist() == trained["success"].tolist()
    pd.testing.assert_series_equal(stable["first_touch_step"], trained["first_touch_step"])
    pd.testing.assert_series_equal(stable["speed_at_first_touch"], trained["speed_at_first_touch"])
    touched = trained["success"]
    assert (
        trained.loc[touched, "first_touch_step"]
        .eq(trained.loc[touched, "episode_length_steps"])
        .all()
    )
    # A stable rollout ends on a crash, on stable success or at the duration, never earlier.
    assert (stable["episode_length_steps"] >= trained["episode_length_steps"]).all()
    assert (stable[["success", "collision", "timeout"]].sum(axis=1) == 1).all()
    assert stable["success"].tolist() == stable["success_stable"].tolist()
    assert stable.loc[stable["timeout"], "episode_length_steps"].eq(40).all()
    assert (stable["final_speed"] >= 0).all()
    for rate in ("success_loose", "success_strict", "success_stable"):
        assert summary[f"{rate}_low"] <= summary[f"{rate}_rate"] <= summary[f"{rate}_high"]
    assert summary["success_loose_high"] - summary["success_loose_low"] > 0
    assert set(pd.read_csv(run_dir / "evaluation-stable" / "summary.csv")) == set(summary)

    with pytest.raises(ValueError, match="termination"):
        evaluate(run_dir, seeds, termination="loose")
    with pytest.raises(ValueError, match="q"):
        evaluate(run_dir, seeds, definitions={"q": 1})
    evaluate(run_dir, seeds[:1], termination="stable", definitions={"k": 3, "p": 1.0})
    assert pd.read_csv(run_dir / "evaluation-stable-k=3" / "summary.csv")["k"].tolist() == [3]


class ParkedEnv(RobustParkingEnv):
    """Starts the car on its goal, at rest."""

    def _reset(self) -> None:
        super()._reset()
        self.vehicle.position = self.vehicle.goal.position.copy()
        self.vehicle.heading = self.vehicle.goal.heading


class Still:
    def predict(self, observation, deterministic=True):
        return np.zeros(2), None


def test_stable_rollout_ends_after_the_hold_and_the_trained_one_at_the_touch() -> None:
    env = ParkedEnv({"duration": 4} | NEVER)
    try:
        episode = run_episode(env, Still(), seed=0, stable=True)
    finally:
        env.close()
    assert episode["success"] and episode["success_stable"]
    # The reset state is row 0 of the trajectory and already strict: four steps complete the hold.
    assert episode["stable_step"] == episode["episode_length_steps"] == 4
    assert episode["success_loose"] and episode["success_strict"]
    assert episode["first_touch_step"] == 0 and episode["speed_at_first_touch"] == 0
    assert episode["final_speed"] == 0 and episode["action_roughness"] == 0
    assert np.isnan(episode["path_efficiency"])  # the car never moved

    env = ParkedEnv({"duration": 4})
    try:
        episode = run_episode(env, Still(), seed=0)
    finally:
        env.close()
    assert episode["success"] and episode["episode_length_steps"] == 1
    assert episode["success_loose"] and episode["first_touch_step"] == 0
    assert not episode["success_stable"] and episode["stable_step"] is None
