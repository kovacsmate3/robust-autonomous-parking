"""The results report on a hand-written results tree: two families with two seeds each."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from autonomous_parking.evaluation.report import mcnemar, report, scene, wilson

TEST_SEEDS = [1_000_000, 1_000_001, 1_000_002, 1_000_003]
# Per run: evaluation success flags, final position errors and training monitor files, each
# file a list of (episode length, is_success, crashed).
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
}
ENVIRONMENTS = {
    "alpha": {"vehicles_count": 0, "trees_count": 0, "random_start": False},
    "beta": {"vehicles_count": 10, "trees_count": 5, "random_start": False},
}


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


@pytest.fixture
def results(tmp_path: Path) -> Path:
    root = tmp_path / "results"
    for name, spec in RUNS.items():
        family = name.split("-seed")[0]
        run_dir = root / "models" / name
        run_dir.mkdir(parents=True)
        run = {
            "algorithm": "sac" if family == "alpha" else "ppo",
            "seed": int(name[-1]),
            "commit": "abc1234",
            "total_timesteps": 30000,
            "environment": ENVIRONMENTS[family],
        }
        (run_dir / "run.yaml").write_text(yaml.safe_dump(run), encoding="utf-8")
        for i, episodes in enumerate(spec["monitors"]):
            lines = ['#{"t_start": 0, "env_id": "None"}', "r,l,t,is_success,crashed"]
            lines += [f"-1.0,{length},1.0,{s},{c}" for length, s, c in episodes]
            (run_dir / f"{i}.monitor.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        write_episodes(run_dir / "evaluation", spec["success"], spec["position"])
        write_episodes(run_dir / "evaluation-noise-0.02", spec["success"][::-1], spec["position"])
        if family == "alpha":
            write_episodes(run_dir / "evaluation-vehicles_count=10", spec["success"], [1.0] * 4)
            stable = run_dir / "evaluation-stable"
            stable.mkdir()
            pd.DataFrame(
                {
                    "seed": TEST_SEEDS,
                    "success_loose": spec["success"],
                    "success_strict": [True, False, False, False],
                    "success_stable": [False] * 4,
                    "speed_at_first_touch": [2.0, 3.0, float("nan"), 4.0],
                    "final_speed": [0.5] * 4,
                    "path_efficiency": [0.8] * 4,
                    "action_roughness": [0.1] * 4,
                }
            ).to_csv(stable / "episodes.csv", index=False)
    return root


def test_report_tables_figures_and_markdown(results: Path, capsys: pytest.CaptureFixture) -> None:
    doc = results.parent / "docs" / "results-generated.md"
    report(results, pairs=["alpha:beta", "alpha:gamma"], doc=doc)
    assert "pair alpha:gamma: no runs for gamma" in capsys.readouterr().out

    runs = pd.read_csv(results / "tables" / "runs.csv").set_index("run")
    assert runs.index.tolist() == [f"models/{name}" for name in RUNS]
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
