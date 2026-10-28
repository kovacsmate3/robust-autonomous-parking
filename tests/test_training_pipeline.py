"""End-to-end test of the shared training and evaluation pipeline."""

from pathlib import Path

import pandas as pd
import pytest
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from autonomous_parking.evaluation.evaluate import evaluate
from autonomous_parking.training.train import MODEL_FILE, RUN_FILE, stage_config, train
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
    )

    run = load_config(run_dir / RUN_FILE)
    assert (run["algorithm"], run["seed"]) == (algo, 3)
    assert run["environment"] == environment
    assert run["algorithm_config"] == settings
    assert run["commit"]
    assert (run_dir / MODEL_FILE).exists()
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

    evaluate(run_dir, seeds=[100], output=tmp_path / "short", overrides={"duration": 1})
    assert pd.read_csv(tmp_path / "short" / "episodes.csv")["episode_length_steps"].le(5).all()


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
