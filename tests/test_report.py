"""The results report on a hand-written results tree: two families with two seeds each, and a
third whose seeds crashed, resumed from a checkpoint and restarted from scratch."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from autonomous_parking.evaluation.report import (
    heldout_scene,
    mcnemar,
    parse_name,
    read_runs,
    report,
    scene,
    wilson,
)

TEST_SEEDS = [1_000_000, 1_000_001, 1_000_002, 1_000_003]
# Per run: evaluation success flags, final position errors and training monitor files, each
# file a list of (episode length, is_success, crashed); ``dead`` runs have no model.zip,
# ``init`` is (parent run, checkpoint step).
RUNS = {
    "alpha-seed0": {
        "success": [True, True, True, False],
        "position": [1.0, 2.0, 3.0, 4.0],
        "monitors": [
            [(5000, False, True), (5000, True, False), (5000, True, False)],
            [(5000, False, False), (5000, False, False), (5000, True, False)],
        ],
    },
    "alpha-seed1": {
        "success": [True, False, True, False],
        "position": [2.0, 2.0, 2.0, 2.0],
        "monitors": [
            [(5000, False, True), (5000, True, False), (5000, False, False)],
            [(5000, False, False), (5000, True, False), (5000, True, False)],
        ],
    },
    "beta-seed0": {
        "success": [True, False, False, False],
        "position": [3.0, 3.0, 3.0, 3.0],
        "monitors": [[(10000, False, True), (10000, True, False)]],
    },
    "beta-seed1": {
        "success": [False, False, False, False],
        "position": [5.0, 5.0, 5.0, 5.0],
        "monitors": [[(10000, False, True), (10000, False, True)]],
    },
    # Killed at 15 000 steps with a checkpoint at 10 000.
    "gamma-seed0": {
        "dead": True,
        "monitors": [[(5000, False, True), (5000, True, False), (5000, True, False)]],
        "checkpoints": [10000],
    },
    # Continued from that checkpoint with its replay buffer: the final seed-0 model.
    "gamma-seed0-r1": {
        "success": [True, True, False, False],
        "position": [1.0, 1.0, 1.0, 1.0],
        "monitors": [[(5000, True, False), (5000, True, False)]],
        "init": ("gamma-seed0", 10000),
        "total_timesteps": 20000,
    },
    # Continued from the same checkpoint with an empty replay buffer: a pilot.
    "gamma-seed0-resumed": {
        "success": [True, True, True, True],
        "position": [1.0, 1.0, 1.0, 1.0],
        "monitors": [[(5000, True, False)]],
        "init": ("gamma-seed0", 10000),
        "total_timesteps": 20000,
    },
    # Killed before its first checkpoint and restarted from scratch.
    "gamma-seed1": {"dead": True, "monitors": [[(5000, False, True)]]},
    "gamma-seed1-b": {
        "success": [False, False, False, False],
        "position": [2.0, 2.0, 2.0, 2.0],
        "monitors": [[(5000, False, True), (5000, True, False)]],
    },
}
ENVIRONMENTS = {
    "alpha": {"vehicles_count": 0, "trees_count": 0, "random_start": False},
    "beta": {"vehicles_count": 10, "trees_count": 5, "random_start": False},
    "gamma": {"vehicles_count": 0, "success_position_tolerance": 1.0},
}
ALIVE = [name for name, spec in RUNS.items() if not spec.get("dead")]


def write_episodes(folder: Path, success: list[bool], position: list[float]) -> None:
    folder.mkdir(parents=True)
    episodes = pd.DataFrame(
        {
            "seed": TEST_SEEDS,
            "success": success,
            "collision": [not s for s in success],
            "timeout": [False] * 4,
            "episode_length_steps": [20] * 4,
            "return": [-5.0] * 4,
            "final_position_error_m": position,
            "final_heading_error_deg": [10.0] * 4,
            "path_length_m": [25.0] * 4,
        }
    )
    episodes.to_csv(folder / "episodes.csv", index=False)
    summary = {"episodes": 4, "success_rate": sum(success) / 4}
    pd.DataFrame([summary]).to_csv(folder / "summary.csv", index=False)


def write_stable_episodes(folder: Path, loose: list[bool]) -> None:
    folder.mkdir(parents=True)
    pd.DataFrame(
        {
            "seed": TEST_SEEDS,
            "success_loose": loose,
            "success_strict": [True, False, False, False],
            "success_stable": [False] * 4,
            "speed_at_first_touch": [2.0, 3.0, float("nan"), 4.0],
            "final_speed": [0.5] * 4,
            "path_efficiency": [0.8] * 4,
            "action_roughness": [0.1] * 4,
        }
    ).to_csv(folder / "episodes.csv", index=False)


@pytest.fixture
def results(tmp_path: Path) -> Path:
    root = tmp_path / "results"
    for name, spec in RUNS.items():
        family, rest = name.split("-seed")
        run_dir = root / "models" / name
        run_dir.mkdir(parents=True)
        run = {
            "algorithm": "ppo" if family == "beta" else "sac",
            "seed": int(rest[0]),
            "commit": "abc1234",
            "total_timesteps": spec.get("total_timesteps", 30000),
            "environment": ENVIRONMENTS[family],
        }
        if "init" in spec:
            parent, step = spec["init"]
            checkpoint = root / "models" / parent / "checkpoints" / f"rl_model_{step}_steps.zip"
            run["init"] = str(checkpoint)
        (run_dir / "run.yaml").write_text(yaml.safe_dump(run), encoding="utf-8")
        for step in spec.get("checkpoints", []):
            (run_dir / "checkpoints").mkdir(exist_ok=True)
            (run_dir / "checkpoints" / f"rl_model_{step}_steps.zip").touch()
        for i, episodes in enumerate(spec["monitors"]):
            lines = ['#{"t_start": 0, "env_id": "None"}', "r,l,t,is_success,crashed"]
            lines += [f"-1.0,{length},1.0,{s},{c}" for length, s, c in episodes]
            (run_dir / f"{i}.monitor.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if spec.get("dead"):
            continue
        (run_dir / "model.zip").touch()
        write_episodes(run_dir / "evaluation", spec["success"], spec["position"])
        write_episodes(run_dir / "evaluation-noise-0.02", spec["success"][::-1], spec["position"])
        if family == "alpha":
            write_episodes(run_dir / "evaluation-vehicles_count=10", spec["success"], [1.0] * 4)
            write_episodes(run_dir / "evaluation-trees_count=5", spec["success"], [1.0] * 4)
            write_stable_episodes(run_dir / "evaluation-stable", spec["success"])
            write_stable_episodes(run_dir / "evaluation-stable-vehicles_count=10", spec["success"])
            noisy = run_dir / "evaluation-stable-observation_noise=0.02"
            write_stable_episodes(noisy, spec["success"][::-1])
    return root


def test_report_tables_figures_and_markdown(results: Path, capsys: pytest.CaptureFixture) -> None:
    doc = results.parent / "docs" / "results-generated.md"
    report(results, pairs=["alpha:beta", "alpha:delta"], doc=doc)
    out = capsys.readouterr().out
    assert "pair alpha:delta: no runs for delta" in out
    assert "skipped 2 runs without model.zip: models/gamma-seed0, models/gamma-seed1" in out

    runs = pd.read_csv(results / "tables" / "runs.csv").set_index("run")
    assert sorted(runs.index) == sorted(f"models/{name}" for name in ALIVE)
    resumed = runs.loc["models/gamma-seed0-r1"]
    assert (resumed["family"], resumed["seed"], resumed["scene"]) == (
        "gamma",
        0,
        "empty-lot-strict",
    )
    assert (resumed["total_timesteps"], resumed["trained_steps"]) == (30000, 20000)
    assert (resumed["resumed_from"], resumed["pilot"]) == ("gamma-seed0", False)
    pilot = runs.loc["models/gamma-seed0-resumed"]
    assert (pilot["family"], pilot["resumed_from"], pilot["pilot"]) == (
        "gamma-resumed",
        "gamma-seed0",
        True,
    )
    assert (pilot["total_timesteps"], pilot["trained_steps"]) == (30000, 15000)
    restart = runs.loc["models/gamma-seed1-b"]
    assert (restart["family"], restart["seed"], restart["trained_steps"]) == ("gamma", 1, 10000)
    assert pd.isna(restart["resumed_from"]) and not restart["pilot"]
    alpha0 = runs.loc["models/alpha-seed0"]
    assert (alpha0["family"], alpha0["seed"], alpha0["algorithm"]) == ("alpha", 0, "sac")
    assert (alpha0["scene"], runs.loc["models/beta-seed0", "scene"]) == (
        "empty-lot",
        "cars10-trees5",
    )
    assert (alpha0["total_timesteps"], alpha0["trained_steps"]) == (30000, 30000)
    assert runs.loc["models/beta-seed0", "trained_steps"] == 20000
    assert alpha0["commit"] == "abc1234"
    assert (alpha0["episodes"], alpha0["success_rate"], alpha0["collision_rate"]) == (4, 0.75, 0.25)
    assert alpha0["mean_final_position_error_m"] == 2.5
    assert (alpha0["success_strict_rate"], alpha0["mean_final_speed"]) == (0.25, 0.5)
    assert alpha0["mean_speed_at_first_touch"] == pytest.approx(3.0)  # the NaN is skipped
    assert pd.isna(runs.loc["models/beta-seed0", "success_strict_rate"])

    evaluations = pd.read_csv(results / "tables" / "evaluations.csv")
    row = evaluations.set_index(["run", "evaluation", "metric"]).loc[
        ("models/alpha-seed0", "evaluation", "success_rate")
    ]
    assert row["value"] == 0.75
    assert (row["wilson_low"], row["wilson_high"]) == pytest.approx((0.3006, 0.9544), abs=1e-4)

    families = pd.read_csv(results / "tables" / "families.csv").set_index(
        ["family", "evaluation", "metric"]
    )
    success = families.loc[("alpha", "evaluation", "success_rate")]
    assert (success["seeds"], success["mean"]) == (2, 0.625)
    assert success["std"] == pytest.approx(0.1768, abs=1e-4)
    # Resampling two seeds gives the means 0.5, 0.625 and 0.75, so the interval is the range.
    assert (success["ci_low"], success["ci_high"]) == (0.5, 0.75)
    assert success["per_seed"] == "0.75/0.5"
    error = families.loc[("alpha", "evaluation", "mean_final_position_error_m")]
    assert (error["mean"], error["std"]) == pytest.approx((2.25, 0.3536), abs=1e-4)
    assert families.loc[("beta", "evaluation", "success_rate"), "mean"] == 0.125
    assert families.loc[("alpha", "evaluation-noise-0.02", "success_rate"), "mean"] == 0.625
    assert families.loc[("alpha", "evaluation-stable", "success_stable_rate"), "mean"] == 0.0
    assert ("beta", "evaluation-stable", "success_loose_rate") not in families.index
    assert ("beta", "evaluation-vehicles_count=10", "success_rate") not in families.index
    # The resumed seed 0 and the restarted seed 1 make the family; the pilot stays out.
    gamma = families.loc[("gamma", "evaluation", "success_rate")]
    assert (gamma["seeds"], gamma["mean"], gamma["per_seed"]) == (2, 0.25, "0.5/0")
    assert "gamma-resumed" not in families.index.unique("family")
    assert "models/gamma-seed0-resumed" in set(evaluations["run"])

    paired = pd.read_csv(results / "tables" / "paired.csv")
    assert set(paired["pair"]) == {"alpha:beta"}
    assert set(paired["evaluation"]) == {"evaluation", "evaluation-noise-0.02"}
    success = paired[(paired["evaluation"] == "evaluation") & (paired["metric"] == "success_rate")]
    assert len(success) == 4  # every seed of alpha against every seed of beta
    pair = success.set_index(["seed_a", "seed_b"])
    # alpha-seed0 parks scenarios 1-3, beta-seed0 only scenario 1: 2 discordant, all for alpha.
    assert pair.loc[(0, 0), ["scenarios", "mean_a", "mean_b", "diff"]].tolist() == [
        4,
        0.75,
        0.25,
        0.5,
    ]
    assert pair.loc[(0, 0), ["mcnemar_b", "mcnemar_c", "mcnemar_p"]].tolist() == [2, 0, 0.5]
    assert pair.loc[(1, 0), ["mcnemar_b", "mcnemar_c", "mcnemar_p"]].tolist() == [1, 0, 1.0]
    assert pair.loc[(1, 1), "ci_low"] <= 0.5 <= pair.loc[(1, 1), "ci_high"]
    position = paired[
        (paired["evaluation"] == "evaluation") & (paired["metric"] == "mean_final_position_error_m")
    ].set_index(["seed_a", "seed_b"])
    assert position.loc[(1, 1), "diff"] == -3.0
    assert pd.isna(position.loc[(1, 1), "mcnemar_p"])

    figures = results / "figures"
    for name in (
        "learning_curves_empty-lot",
        "learning_curves_cars10-trees5",
        "learning_curves_empty-lot-strict",
        "success_by_definition",
        "heldout_scenes",
        "noise",
        "final_errors",
    ):
        assert (figures / f"{name}.png").stat().st_size > 0

    text = doc.read_text(encoding="utf-8")
    assert text.startswith("# Generated results")
    assert "at commit `" in text and "on 20" in text
    assert "| alpha | 2 | 62.5 ± 17.7 [50.0, 75.0] |" in text
    assert "### `evaluation-noise-0.02`" in text
    assert "### `alpha` minus `beta`" in text
    assert "![learning_curves_empty-lot](../results/figures/learning_curves_empty-lot.png)" in text


def test_read_runs_skips_dead_runs_and_stitches_resumed_curves(results: Path) -> None:
    runs = {run["run"]: run for run in read_runs(results)}
    assert "models/gamma-seed0" not in runs and "models/gamma-seed1" not in runs
    assert runs["models/alpha-seed0"]["curve"].to_dict() == {10000: 0.0, 20000: 0.5, 30000: 1.0}
    # The parent's episodes up to the 10 000-step checkpoint, then the run's own 10 000 steps.
    assert runs["models/gamma-seed0-r1"]["curve"].to_dict() == {10000: 0.5, 20000: 1.0}
    assert runs["models/gamma-seed1-b"]["curve"].to_dict() == {10000: 0.5}


def test_run_names_and_evaluation_folders() -> None:
    assert parse_name("ppo-obstacles-seed1") == ("ppo-obstacles", 1, False)
    assert parse_name("sac-her-strict-seed0-b") == ("sac-her-strict", 0, False)
    assert parse_name("sac-plain-strict-seed2-c-r1") == ("sac-plain-strict", 2, False)
    assert parse_name("sac-her-strict-seed2-r1-r2") == ("sac-her-strict", 2, False)
    assert parse_name("sac-her-strict-seed0-resumed") == ("sac-her-strict-resumed", 0, True)
    assert parse_name("sac-her-seed0-c500-sb3defaults") == ("sac-her-c500-sb3defaults", 0, False)
    assert parse_name("bc-pilot") == ("bc-pilot", None, False)
    assert (
        heldout_scene("evaluation-vehicles_count=10-trees_count=5")
        == "vehicles_count=10-trees_count=5"
    )
    assert heldout_scene("evaluation-stable-random_start=True") == "random_start=True"
    for folder in (
        "evaluation",
        "evaluation-stable",
        "evaluation-rerun",
        "evaluation-noise-0.02",
        "evaluation-stable-observation_noise=0.02",
        "evaluation-success_position_tolerance=None-success_heading_tolerance_degrees=None",
    ):
        assert heldout_scene(folder) is None


def test_mcnemar_exact_binomial() -> None:
    assert mcnemar(0, 0) == 1.0
    assert mcnemar(5, 1) == pytest.approx(0.21875)  # 2 * P(X <= 1), X ~ Binomial(6, 1/2)
    assert mcnemar(10, 0) == pytest.approx(2 / 1024)
    assert mcnemar(3, 3) == 1.0


def test_wilson_and_scene() -> None:
    assert wilson(0, 4) == pytest.approx((0.0, 0.4899), abs=1e-4)
    assert wilson(2, 4) == pytest.approx((0.1500, 0.8500), abs=1e-4)
    assert scene({}) == "empty-lot"
    assert scene({"vehicles_count": 0, "success_position_tolerance": 1.0}) == "empty-lot-strict"
    assert scene({"vehicles_count_range": [5, 10], "random_start": True}) == "cars5-10-random-start"
