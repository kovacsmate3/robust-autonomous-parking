"""Regenerate every results table and figure from the run directories: ``uv run poe report``.

Reads every ``<results>/<group>/<run>/run.yaml`` (groups such as ``models`` and
``release-models``), the run's training ``*.monitor.csv`` files and every
``evaluation*/episodes.csv`` under it, and writes

* ``<results>/tables/``: ``runs.csv`` (one row per run with the metrics of ``evaluation/``,
  plus those of ``evaluation-stable/`` when present), ``evaluations.csv`` (one row per run,
  evaluation folder and metric; rates carry a Wilson 95% interval over the episodes),
  ``families.csv`` (the same per family: seeds, mean, std and a 95% percentile bootstrap
  interval over seeds) and ``paired.csv`` (``--pair A:B``: two families on the shared scenario
  seeds, seed pair by seed pair, with a bootstrap interval of the per-scenario difference and
  McNemar's exact test for success flags);
* ``<results>/figures/``: learning curves per training scene, success by definition, held-out
  scenes, noise levels and final errors;
* ``docs/results-generated.md`` with every table rendered as Markdown.

A family is the run name without ``-seedN``. When a family exists under several groups,
``release-models`` keeps the plain name and the others get ``@<group>`` appended.

Crashed runs: a run directory without ``model.zip`` is dead (killed by a crash, possibly with
checkpoints) and is left out of every table and figure. A from-scratch restart
``<family>-seedN-b`` (``-c``, ``-d``, ...) belongs to the family and seed without the letter. A
resumed run ``<name>-r<k>`` (``--init`` from a checkpoint of ``<name>``, with its replay buffer)
is the final model of that seed; its family and seed are those of ``<name>``. Whenever ``init``
is ``<parent>/checkpoints/rl_model_<n>_steps.zip`` of a run in the same group, the learning
curve is the parent's monitor history up to step ``n`` followed by the run's own, offset by
``n``, and ``total_timesteps`` and ``trained_steps`` include those ``n`` steps (``runs.csv``
column ``resumed_from``). Runs named ``*-seedN-resumed`` were resumed with an empty replay
buffer and are pilots: ``runs.csv`` and ``evaluations.csv`` keep them with ``pilot`` set, the
families, paired comparisons and figures leave them out.
"""

import argparse
import functools
import math
import os
import re
import subprocess
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from autonomous_parking.utils.config import load_config

matplotlib.use("Agg")

DEFAULT_PAIRS = (
    "ppo-3m:sac-her",
    "sac-her:sac-plain",
    "ddpg-her:ddpg-plain",
    "sac-her-strict:sac-plain-strict",
)
RESAMPLES = 10_000
BIN = 10_000  # training steps per learning-curve point
SEED_SUFFIX = re.compile(r"-seed(\d+)")
RESTART_SUFFIX = re.compile(r"(-seed\d+)-[a-z]$")  # from-scratch restart after a crash
RESUMED_SUFFIX = re.compile(r"(-r\d+)+$")  # continued from a checkpoint of the name before it
PILOT_SUFFIX = re.compile(r"-seed\d+-resumed$")
CHECKPOINT = re.compile(r"^rl_model_(\d+)_steps\.zip$")
NOISE_FOLDER = re.compile(r"^evaluation-(?:noise-|stable-observation_noise=)([\d.]+)$")
DEFINITIONS = ("loose", "strict", "stable")
MAIN_METRICS = (
    "success_rate",
    "collision_rate",
    "timeout_rate",
    "mean_final_position_error_m",
    "mean_final_heading_error_deg",
    "mean_episode_length_steps",
)
# One colour per family in a fixed order; every eight families the line style and hatching change.
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
LINESTYLES = ("-", "--", ":", "-.")
HATCHES = (None, "//", "..", "xx")


# Reading the run directories


def scene(environment: dict[str, Any]) -> str:
    """Short name of the training scene, safe for a file name, e.g. ``cars10-trees5``."""
    cars = environment.get("vehicles_count_range") or environment.get("vehicles_count") or 0
    parts = []
    if cars:
        parts.append("cars" + "-".join(map(str, cars if isinstance(cars, list) else [cars])))
    if environment.get("trees_count"):
        parts.append(f"trees{environment['trees_count']}")
    parts = parts or ["empty-lot"]
    if environment.get("random_start"):
        parts.append("random-start")
    if environment.get("success_position_tolerance") is not None:
        parts.append("strict")
    return "-".join(parts)


def training_episodes(run_dir: Path) -> pd.DataFrame:
    """Every training episode's end step, length and success, from the ``*.monitor.csv`` files."""
    files = sorted(run_dir.glob("*.monitor.csv"))
    frames = [pd.DataFrame({"step": [], "length": [], "success": []})]  # typed when no file
    for file in files:
        # Parallel environments step in lockstep, so an episode that ends after s steps of its
        # own environment ends about len(files) * s steps into training.
        episodes = pd.read_csv(file, skiprows=1, on_bad_lines="skip")
        success = episodes["is_success"].astype(bool) & ~episodes["crashed"].astype(bool)
        step = episodes["l"].cumsum() * len(files)
        frames.append(pd.DataFrame({"step": step, "length": episodes["l"], "success": success}))
    return pd.concat(frames)


def curve(episodes: pd.DataFrame) -> pd.Series:
    """Training success rate per ``BIN`` steps (index: bin end)."""
    bins = np.ceil(episodes["step"] / BIN).astype(int) * BIN
    return episodes["success"].astype(bool).groupby(bins).mean().sort_index()


def parse_name(name: str) -> tuple[str, int | None, bool]:
    """``(family, seed, pilot)`` of a run directory name; see the module docstring."""
    base = RESTART_SUFFIX.sub(r"\1", RESUMED_SUFFIX.sub("", name))
    match = SEED_SUFFIX.search(base)
    seed = int(match.group(1)) if match else None
    return SEED_SUFFIX.sub("", base, count=1), seed, bool(PILOT_SUFFIX.search(name))


def checkpoint_init(config: dict[str, Any]) -> tuple[str, int] | None:
    """``(parent, step)`` when ``init`` is ``<parent>/checkpoints/rl_model_<step>_steps.zip``."""
    parts = re.split(r"[\\/]", str(config.get("init") or ""))
    match = CHECKPOINT.match(parts[-1])
    if len(parts) < 3 or parts[-2] != "checkpoints" or not match:
        return None
    return parts[-3], int(match.group(1))


def history(run: dict[str, Any]) -> tuple[int, pd.DataFrame]:
    """Steps trained and the training episodes, after those of the run it resumed, if any."""
    own = run["history"]
    if run["parent"] is None:
        return int(own["length"].sum()), own
    step = run["resumed_at"]
    before = history(run["parent"])[1]
    return step + int(own["length"].sum()), pd.concat(
        [before[before["step"] <= step], own.assign(step=own["step"] + step)]
    )


def read_runs(results: Path) -> list[dict[str, Any]]:
    """Every run with a ``model.zip``; dead runs only lend their history to resumed runs."""
    runs = []
    for run_file in sorted(results.glob("*/*/run.yaml")):
        run_dir, config = run_file.parent, load_config(run_file)
        family, seed, pilot = parse_name(run_dir.name)
        runs.append(
            {
                "run": f"{run_dir.parent.name}/{run_dir.name}",
                "group": run_dir.parent.name,
                "name": run_dir.name,
                "family": family,
                "seed": config.get("seed") if seed is None else seed,
                "pilot": pilot,
                "algorithm": config.get("algorithm"),
                "scene": scene(config.get("environment") or {}),
                "total_timesteps": config.get("total_timesteps"),
                "commit": config.get("commit"),
                "alive": (run_dir / "model.zip").is_file(),
                "init": checkpoint_init(config),
                "history": training_episodes(run_dir),
                "episodes": {
                    folder.name: pd.read_csv(folder / "episodes.csv")
                    for folder in sorted(run_dir.glob("evaluation*"))
                    if (folder / "episodes.csv").is_file()
                },
            }
        )
    by_name = {(run["group"], run["name"]): run for run in runs}
    for run in runs:
        init = run.pop("init")
        run["parent"] = by_name.get((run["group"], init[0])) if init else None
        run["resumed_at"] = init[1] if run["parent"] else 0
        run["resumed_from"] = run["parent"]["name"] if run["parent"] else None
    for run in runs:
        run["trained_steps"], episodes = history(run)
        run["curve"] = curve(episodes)
        run["total_timesteps"] = (run["total_timesteps"] or 0) + run["resumed_at"]
    if dead := [run["run"] for run in runs if not run["alive"]]:
        print(f"skipped {len(dead)} runs without model.zip: {', '.join(dead)}")
    runs = [run for run in runs if run["alive"]]
    seeds: dict[tuple[str, Any], str] = {}
    for run in runs:
        key = (run["group"], run["family"], run["seed"])
        if not run["pilot"] and seeds.setdefault(key, run["run"]) != run["run"]:
            print(f"{run['run']} and {seeds[key]} are both seed {run['seed']} of {run['family']}")
    order = {group: (group != "release-models", group) for group in {r["group"] for r in runs}}
    first: dict[str, str] = {}
    for run in sorted(runs, key=lambda r: order[r["group"]]):
        if run["group"] != first.setdefault(run["family"], run["group"]):
            run["family"] += f"@{run['group']}"
    return runs


# Statistics: per seed over the episodes, over seeds, and paired over scenarios


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of a rate over ``n`` episodes."""
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


@functools.cache
def resample_counts(n: int) -> np.ndarray:
    """How often each of ``n`` values is drawn in each of ``RESAMPLES`` resamples."""
    draws = np.random.default_rng(0).integers(0, n, (RESAMPLES, n))
    counts = np.zeros((RESAMPLES, n))
    np.add.at(counts, (np.arange(RESAMPLES)[:, None], draws), 1)
    return counts


def bootstrap_ci(values: np.ndarray) -> tuple[float, float]:
    """95% percentile interval of the mean over ``RESAMPLES`` resamples with replacement."""
    means = resample_counts(len(values)) @ values / len(values)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for the discordant counts ``b`` (A only) and ``c``."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def metric_name(column: str, flag: bool) -> str:
    """The summary.csv name of an episodes.csv column: ``success_rate``, ``mean_return``."""
    return f"{column}_rate" if flag else f"mean_{column}"


def metric_rows(run: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per evaluation folder and metric: the rate of a flag, the mean of a number."""
    rows = []
    for evaluation, episodes in run["episodes"].items():
        for column in episodes.columns.drop("seed", errors="ignore"):
            values = episodes[column]
            if not is_numeric_dtype(values) or len(values) == 0:
                continue
            flag = is_bool_dtype(values)
            low, high = wilson(int(values.sum()), len(values)) if flag else (np.nan, np.nan)
            rows.append(
                {
                    "run": run["run"],
                    "family": run["family"],
                    "seed": run["seed"],
                    "evaluation": evaluation,
                    "metric": metric_name(column, flag),
                    "episodes": len(values),
                    "value": float(values.mean()),
                    "wilson_low": low,
                    "wilson_high": high,
                }
            )
    return rows


def run_table(runs: list[dict[str, Any]], evaluations: pd.DataFrame) -> pd.DataFrame:
    keys = ("run", "family", "seed", "algorithm", "scene", "total_timesteps", "trained_steps")
    keys += ("resumed_from", "pilot")
    rows = []
    for run in runs:
        row = {key: run[key] for key in keys} | {"commit": run["commit"]}
        mine = evaluations[evaluations["run"] == run["run"]]
        for evaluation in ("evaluation", "evaluation-stable"):
            metrics = mine[mine["evaluation"] == evaluation]
            if len(metrics):
                row.setdefault("episodes", int(metrics["episodes"].iloc[0]))
            for metric, value in zip(metrics["metric"], metrics["value"], strict=True):
                row.setdefault(metric, value)
        rows.append(row)
    return pd.DataFrame(rows)


def family_table(evaluations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (family, evaluation, metric), group in evaluations.groupby(
        ["family", "evaluation", "metric"]
    ):
        values = group.sort_values("seed")["value"].to_numpy()
        low, high = bootstrap_ci(values)
        rows.append(
            {
                "family": family,
                "evaluation": evaluation,
                "metric": metric,
                "seeds": len(values),
                "mean": values.mean(),
                "std": values.std(ddof=1) if len(values) > 1 else np.nan,
                "ci_low": low,
                "ci_high": high,
                "per_seed": "/".join(f"{value:.4g}" for value in values),
            }
        )
    return pd.DataFrame(rows)


PAIRED_COLUMNS = (
    "pair", "evaluation", "seed_a", "seed_b", "metric", "scenarios", "mean_a", "mean_b",
    "diff", "ci_low", "ci_high", "mcnemar_b", "mcnemar_c", "mcnemar_p",
)  # fmt: skip


def paired_rows(runs: list[dict[str, Any]], pairs: Sequence[str]) -> list[dict[str, Any]]:
    """Every seed of A against every seed of B on the scenario seeds both played."""
    by_family: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        by_family.setdefault(run["family"], []).append(run)
    rows = []
    for pair in pairs:
        a, b = pair.split(":")
        if missing := [family for family in (a, b) if family not in by_family]:
            print(f"pair {pair}: no runs for {', '.join(missing)}")
            continue
        for run_a in by_family[a]:
            for run_b in by_family[b]:
                for evaluation in sorted(run_a["episodes"].keys() & run_b["episodes"].keys()):
                    episodes_a = run_a["episodes"][evaluation]
                    merged = episodes_a.merge(
                        run_b["episodes"][evaluation], on="seed", suffixes=("_a", "_b")
                    )
                    for column in episodes_a.columns.drop("seed", errors="ignore"):
                        x, y = merged.get(f"{column}_a"), merged.get(f"{column}_b")
                        if y is None or not is_numeric_dtype(x) or len(x) == 0:
                            continue
                        diff = x.to_numpy(dtype=float) - y.to_numpy(dtype=float)
                        diff = diff[np.isfinite(diff)]  # e.g. speed at first touch: no touch
                        if len(diff) == 0:
                            continue
                        low, high = bootstrap_ci(diff)
                        flag = is_bool_dtype(x) and is_bool_dtype(y)
                        discordant = (int((x & ~y).sum()), int((~x & y).sum())) if flag else ()
                        rows.append(
                            {
                                "pair": pair,
                                "evaluation": evaluation,
                                "seed_a": run_a["seed"],
                                "seed_b": run_b["seed"],
                                "metric": metric_name(column, flag),
                                "scenarios": len(diff),
                                "mean_a": float(x.mean()),
                                "mean_b": float(y.mean()),
                                "diff": float(diff.mean()),
                                "ci_low": low,
                                "ci_high": high,
                                "mcnemar_b": discordant[0] if flag else np.nan,
                                "mcnemar_c": discordant[1] if flag else np.nan,
                                "mcnemar_p": mcnemar(*discordant) if flag else np.nan,
                            }
                        )
    return rows


# Figures


def family_styles(families: Sequence[str]) -> dict[str, dict[str, Any]]:
    return {
        family: {
            "color": PALETTE[i % len(PALETTE)],
            "linestyle": LINESTYLES[i // len(PALETTE) % len(LINESTYLES)],
            "hatch": HATCHES[i // len(PALETTE) % len(HATCHES)],
        }
        for i, family in enumerate(families)
    }


def stat(families: pd.DataFrame, family: str, evaluation: str, metric: str) -> tuple | None:
    """``(mean, ci_low, ci_high)`` of a family's metric in an evaluation folder, if present."""
    try:
        row = families.loc[(family, evaluation, metric)]
    except KeyError:
        return None
    return row["mean"], row["ci_low"], row["ci_high"]


def grouped_bars(
    ax: plt.Axes, labels: Sequence[str], series: dict[str, list], styles: dict
) -> None:
    """One bar per series at each label, with its interval as an asymmetric error bar."""
    width = 0.8 / len(series)
    x = np.arange(len(labels))
    for i, (name, stats) in enumerate(series.items()):
        means = [s[0] if s else np.nan for s in stats]
        errors = [
            [s[0] - s[1] if s else 0 for s in stats],
            [s[2] - s[0] if s else 0 for s in stats],
        ]
        ax.bar(
            x - 0.4 + width * (i + 0.5),
            means,
            width,
            yerr=errors,
            label=name,
            color=styles[name]["color"],
            hatch=styles[name]["hatch"],
            capsize=2,
            error_kw={"linewidth": 0.8},
        )
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)


def save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_learning_curves(runs: list[dict[str, Any]], styles: dict, figures: Path) -> list[Path]:
    paths = []
    for scene_name in sorted({run["scene"] for run in runs}):
        fig, ax = plt.subplots(figsize=(7, 4))
        for family in sorted({r["family"] for r in runs if r["scene"] == scene_name}):
            curves = [r["curve"] for r in runs if r["family"] == family and len(r["curve"])]
            if not curves:
                continue
            table = pd.concat(curves, axis=1).sort_index()  # a column per seed, NaN past its end
            style = styles[family]
            ax.plot(
                table.index,
                table.mean(axis=1),
                label=f"{family} ({table.shape[1]})",
                color=style["color"],
                linestyle=style["linestyle"],
            )
            ax.fill_between(
                table.index, table.min(axis=1), table.max(axis=1), color=style["color"], alpha=0.15
            )
        ax.set(
            xscale="log",
            xlabel="environment steps",
            ylabel=f"training success per {BIN // 1000}k steps",
            ylim=(-0.02, 1),  # a curve at 0 stays visible above the axis line
            title=f"Learning curves, {scene_name} (mean and min-max over seeds)",
        )
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        paths.append(save(fig, figures / f"learning_curves_{scene_name}.png"))
    return paths


def definitions(families: pd.DataFrame, family: str, stable: str, loose: str) -> list:
    """Loose, strict and stable success stats: the three rates of the stable-termination folder,
    or only the loose folder's rate when there is no stable folder."""
    stats = [stat(families, family, stable, f"success_{d}_rate") for d in DEFINITIONS]
    stats[0] = stats[0] or stat(families, family, loose, "success_rate")
    return stats


def plot_success_by_definition(families: pd.DataFrame, names: list[str], figures: Path) -> Path:
    by_family = [
        definitions(families, family, "evaluation-stable", "evaluation") for family in names
    ]
    series = {d: [stats[i] for stats in by_family] for i, d in enumerate(DEFINITIONS)}
    series = {definition: stats for definition, stats in series.items() if any(stats)}
    fig, ax = plt.subplots(figsize=(max(7, 0.6 * len(names)), 4))
    grouped_bars(ax, names, series, family_styles(list(series)))
    ax.legend(fontsize=7, ncol=len(series))
    ax.set(ylabel="success rate", title="Success by definition (95% bootstrap interval over seeds)")
    return save(fig, figures / "success_by_definition.png")


def heldout_scene(evaluation: str) -> str | None:
    """``vehicles_count=10`` for ``evaluation-vehicles_count=10`` and its ``evaluation-stable-``
    variant; None for the training scene, noise levels and success-definition overrides."""
    name = evaluation.removeprefix("evaluation-").removeprefix("stable-")
    if "=" not in name or name.startswith(("observation_noise=", "success_")):
        return None
    return name


def natural(name: str) -> str:
    """Sort key that puts ``vehicles_count=5`` before ``vehicles_count=10``."""
    return re.sub(r"\d+", lambda match: match.group().zfill(6), name)


def plot_heldout_scenes(families: pd.DataFrame, styles: dict, figures: Path) -> Path:
    scenes = {s for e in families.index.unique("evaluation") if (s := heldout_scene(e))}
    scenes = sorted(scenes, key=natural)
    series = {
        family: [
            definitions(families, family, f"evaluation-stable-{s}", f"evaluation-{s}")
            for s in scenes
        ]
        for family in styles
    }
    series = {family: stats for family, stats in series.items() if any(map(any, stats))}
    width = min(16, max(7, 0.2 * len(scenes) * len(series)))
    fig, axes = plt.subplots(3, 1, figsize=(width, 9), sharex=True)
    for i, (ax, definition) in enumerate(zip(axes, DEFINITIONS, strict=True)):
        if series:
            grouped_bars(
                ax, scenes, {f: [s[i] for s in stats] for f, stats in series.items()}, styles
            )
        ax.set_ylabel(f"{definition} success")
        ax.label_outer()
    if series:
        axes[0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    axes[0].set_title("Held-out scenes (95% bootstrap interval over seeds)")
    return save(fig, figures / "heldout_scenes.png")


def plot_noise(families: pd.DataFrame, styles: dict, figures: Path) -> Path:
    # Per noise level the stable-termination and the loose-only folder; the training scene is 0.
    folders: dict[float, dict[str, str]] = {
        0.0: {"stable": "evaluation-stable", "loose": "evaluation"}
    }
    for evaluation in families.index.unique("evaluation"):
        if match := NOISE_FOLDER.match(evaluation):
            kind = "stable" if evaluation.startswith("evaluation-stable") else "loose"
            folders.setdefault(float(match.group(1)), {})[kind] = evaluation
    levels = sorted(folders)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for family, style in styles.items():
        stats = [
            definitions(families, family, folders[x].get("stable", ""), folders[x].get("loose", ""))
            for x in levels
        ]
        for i, ax in enumerate(axes):
            points = [(x, s[i]) for x, s in zip(levels, stats, strict=True) if s[i]]
            if not any(x > 0 for x, _ in points):
                continue
            x = [level for level, _ in points]
            ax.plot(
                x,
                [s[0] for _, s in points],
                marker="o",
                markersize=4,
                label=family,
                color=style["color"],
                linestyle=style["linestyle"],
            )
            ax.fill_between(
                x,
                [s[1] for _, s in points],
                [s[2] for _, s in points],
                color=style["color"],
                alpha=0.15,
            )
    for ax, definition in zip(axes, DEFINITIONS, strict=True):
        ax.set(
            xlabel="observation noise (fraction of each feature's scale)",
            ylim=(0, 1.05),
            title=f"{definition} success",
        )
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("success rate")
    if axes[0].lines:
        axes[0].legend(fontsize=7)
    fig.suptitle("Robustness to sensor noise (95% bootstrap interval over seeds)")
    return save(fig, figures / "noise.png")


def plot_final_errors(runs: list[dict[str, Any]], styles: dict, figures: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    for family, style in styles.items():
        frames = [r["episodes"].get("evaluation") for r in runs if r["family"] == family]
        frames = [f for f in frames if f is not None and "final_position_error_m" in f]
        if not frames:
            continue
        episodes = pd.concat(frames)
        for success in (True, False):
            subset = episodes[episodes["success"].astype(bool) == success]
            ax.scatter(
                subset["final_position_error_m"],
                subset["final_heading_error_deg"],
                s=12,
                facecolors=style["color"] if success else "none",
                edgecolors=style["color"],
                linewidths=0.8,
                alpha=0.6,
                label=family if success else None,
            )
    ax.set(
        xscale="log",
        xlabel="final position error (m)",
        ylabel="final heading error (degrees)",
        title="Final errors on the training scene (filled: success, hollow: failure)",
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, markerscale=1.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    return save(fig, figures / "final_errors.png")


# Markdown


def markdown_table(table: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(map(str, table.columns)) + " |", "|" + " --- |" * len(table.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


def fmt(metric: str, value: float, signed: bool = False) -> str:
    if pd.isna(value):
        return "-"
    sign = "+" if signed else ""
    return f"{value * 100:{sign}.1f}" if metric.endswith("_rate") else f"{value:{sign}.2f}"


def column_order(metrics: Sequence[str]) -> list[str]:
    """The main metrics first, then the rest (stable-evaluation columns, return, path length)."""
    return [m for m in MAIN_METRICS if m in metrics] + sorted(set(metrics) - set(MAIN_METRICS))


def header(metric: str) -> str:
    name = metric.removeprefix("mean_").removesuffix("_rate").replace("_", " ")
    return f"{name} (%)" if metric.endswith("_rate") else name


def evaluation_order(evaluations: Sequence[str]) -> list[str]:
    """The training scene first, then by name, with the noise levels in numeric order."""

    def key(name: str) -> tuple:
        match = NOISE_FOLDER.match(name)
        return (name != "evaluation", bool(match), float(match.group(1)) if match else 0, name)

    return sorted(evaluations, key=key)


def runs_markdown(runs_table: pd.DataFrame, evaluations: pd.DataFrame) -> str:
    wilson_by_run = evaluations[
        (evaluations["evaluation"] == "evaluation") & (evaluations["metric"] == "success_rate")
    ].set_index("run")
    rows = []
    for run in runs_table.itertuples():
        row = {
            "run": run.run,
            "family": run.family,
            "seed": run.seed,
            "algorithm": run.algorithm,
            "scene": run.scene,
            "steps": run.total_timesteps,
            "trained": run.trained_steps,
            "commit": str(run.commit)[:7],
            "resumed from": run.resumed_from,
            "pilot": run.pilot,
            "episodes": int(run.episodes) if pd.notna(getattr(run, "episodes", None)) else "-",
        }
        if run.run in wilson_by_run.index:
            interval = wilson_by_run.loc[run.run]
            row["success (%) [Wilson 95%]"] = (
                f"{interval['value'] * 100:.0f} "
                f"[{interval['wilson_low'] * 100:.0f}, {interval['wilson_high'] * 100:.0f}]"
            )
        for metric in MAIN_METRICS[1:]:
            if metric in runs_table.columns:
                row[header(metric)] = fmt(metric, getattr(run, metric))
        rows.append(row)
    return markdown_table(pd.DataFrame(rows).fillna("-"))


def families_markdown(families: pd.DataFrame) -> str:
    sections = []
    for evaluation in evaluation_order(families["evaluation"].unique()):
        rows = []
        for family, group in families[families["evaluation"] == evaluation].groupby("family"):
            row = {"family": family, "seeds": int(group["seeds"].iloc[0])}
            by_metric = group.set_index("metric")
            for metric in column_order(by_metric.index):
                m = by_metric.loc[metric]
                cell = fmt(metric, m["mean"])
                if m["seeds"] > 1:
                    cell += (
                        f" ± {fmt(metric, m['std'])} "
                        f"[{fmt(metric, m['ci_low'])}, {fmt(metric, m['ci_high'])}]"
                    )
                row[header(metric)] = cell
            rows.append(row)
        sections.append(f"### `{evaluation}`\n\n{markdown_table(pd.DataFrame(rows).fillna('-'))}")
    return "\n\n".join(sections)


def paired_markdown(paired: pd.DataFrame) -> str:
    if paired.empty:
        return "No pair had runs on both sides."
    sections = []
    for pair, table in paired.groupby("pair", sort=False):
        rows = []
        for evaluation in evaluation_order(table["evaluation"].unique()):
            row: dict[str, Any] = {"evaluation": evaluation}
            subset = table[table["evaluation"] == evaluation]
            for metric in column_order(subset["metric"].unique()):
                m = subset[subset["metric"] == metric]
                diffs = m["diff"].to_numpy()
                agree = max(int((diffs > 0).sum()), int((diffs < 0).sum()))
                low, high = fmt(metric, diffs.min(), True), fmt(metric, diffs.max(), True)
                cell = (
                    f"{fmt(metric, diffs.mean(), True)} [{low}, {high}] ({agree}/{len(diffs)} sign"
                )
                if m["mcnemar_p"].notna().any():
                    cell += f", p<0.05: {int((m['mcnemar_p'] < 0.05).sum())}/{len(diffs)}"
                row[header(metric)] = cell + ")"
            rows.append(row)
        a, b = pair.split(":")
        sections.append(
            f"### `{a}` minus `{b}`\n\n"
            "Mean paired difference over the seed pairs [min, max], how many seed pairs share "
            "the majority sign, and for flags how many have McNemar p < 0.05.\n\n"
            + markdown_table(pd.DataFrame(rows).fillna("-"))
        )
    return "\n\n".join(sections)


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except OSError, subprocess.CalledProcessError:
        return "unknown"


def render(
    results: Path,
    runs_table: pd.DataFrame,
    evaluations: pd.DataFrame,
    families: pd.DataFrame,
    paired: pd.DataFrame,
    figures: Sequence[Path],
    doc: Path,
) -> str:
    links = [Path(os.path.relpath(figure, doc.parent)).as_posix() for figure in figures]
    return "\n\n".join(
        [
            "# Generated results",
            f"Generated by `poe report --results {results.as_posix()}` on {date.today()} "
            f"at commit `{git_commit()}` from {len(runs_table)} runs. Do not edit; rerun instead.",
            "Per family: mean ± std over seeds and the 95% percentile bootstrap interval over "
            f"seeds in brackets ({RESAMPLES:,} resamples). Per run: the Wilson 95% interval "
            "over the evaluation episodes. Paired comparisons play the same scenario seeds: "
            "the per-scenario difference is bootstrapped over scenarios (`paired.csv` has the "
            "interval per seed pair) and success flags get McNemar's exact test.",
            "## Runs",
            runs_markdown(runs_table, evaluations),
            "## Families",
            families_markdown(families),
            "## Paired comparisons",
            paired_markdown(paired),
            "## Figures",
            "\n\n".join(f"![{Path(link).stem}]({link})" for link in links),
            "",
        ]
    )


def report(results: Path, pairs: Sequence[str] = DEFAULT_PAIRS, doc: Path | None = None) -> None:
    doc = doc or Path("docs/results-generated.md")
    runs = read_runs(results)
    if not runs:
        raise SystemExit(f"no <group>/<run>/run.yaml under {results}")
    tables, figures = results / "tables", results / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    compared = [run for run in runs if not run["pilot"]]
    evaluations = pd.DataFrame([row for run in runs for row in metric_rows(run)])
    runs_table = run_table(runs, evaluations)
    families = family_table(evaluations[evaluations["run"].isin([r["run"] for r in compared])])
    paired = pd.DataFrame(paired_rows(compared, pairs), columns=PAIRED_COLUMNS)
    for name, table in (
        ("runs", runs_table),
        ("evaluations", evaluations),
        ("families", families),
        ("paired", paired),
    ):
        table.to_csv(tables / f"{name}.csv", index=False)
    names = sorted({run["family"] for run in compared})
    styles = family_styles(names)
    indexed = families.set_index(["family", "evaluation", "metric"]).sort_index()
    figure_paths = [
        *plot_learning_curves(compared, styles, figures),
        plot_success_by_definition(indexed, names, figures),
        plot_heldout_scenes(indexed, styles, figures),
        plot_noise(indexed, styles, figures),
        plot_final_errors(compared, styles, figures),
    ]
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(
        render(results, runs_table, evaluations, families, paired, figure_paths, doc),
        encoding="utf-8",
    )
    print(f"{len(runs)} runs, {len(names)} families -> {tables}, {figures}, {doc}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument(
        "--pair",
        action="append",
        metavar="A:B",
        help=f"families to compare; repeatable; default: {' '.join(DEFAULT_PAIRS)}",
    )
    parser.add_argument("--doc", type=Path, default=Path("docs/results-generated.md"))
    args = parser.parse_args()
    report(args.results, args.pair or DEFAULT_PAIRS, args.doc)


if __name__ == "__main__":
    main()
