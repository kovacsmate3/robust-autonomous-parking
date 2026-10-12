"""Measured parking baselines and reproducible presentation figures."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from autonomous_parking.data.demonstrations import scenario_hash, task_hash


def episode_metrics(episode: dict) -> dict:
    header, steps = episode["header"], episode["steps"]
    poses = np.asarray([header["pose"], *[step["pose"] for step in steps]], dtype=float)
    goal = np.asarray(header["goal"], dtype=float)
    heading = (poses[-1, 2] - goal[2] + np.pi) % (2 * np.pi) - np.pi
    return {
        "episode": episode["path"],
        "participant": header["participant"],
        "controller": header["controller"],
        "scenario_id": header["scenario_id"],
        "scenario_hash": scenario_hash(header["config"], header["seed"]),
        "task_hash": task_hash(header["config"]),
        "level": header["level"],
        "seed": header["seed"],
        "outcome": episode["reason"],
        "complete": episode["complete"],
        "steps": len(steps),
        "simulated_seconds": len(steps) / header["config"]["policy_frequency"],
        "return": sum(step["reward"] for step in steps),
        "path_length_m": float(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum()),
        "position_error_m": float(np.linalg.norm(poses[-1, :2] - goal[:2])),
        "heading_error_degrees": float(abs(np.rad2deg(heading))),
        "final_speed_m_s": float(poses[-1, 3]),
    }


def aggregate_metrics(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["participant"], row["controller"], row["level"], row["task_hash"])].append(row)
    result = []
    for (participant, controller, level, configuration), attempts in sorted(groups.items()):
        completed = [
            row
            for row in attempts
            if row["complete"] and row["outcome"] in {"success", "crash", "timeout"}
        ]
        successes = sum(row["outcome"] == "success" for row in completed)
        crashes = sum(row["outcome"] == "crash" for row in completed)
        result.append(
            {
                "participant": participant,
                "controller": controller,
                "level": level,
                "task_hash": configuration,
                "attempts": len(attempts),
                "completed": len(completed),
                "aborted_or_interrupted": len(attempts) - len(completed),
                "successes": successes,
                "success_rate": successes / len(completed) if completed else None,
                "success_per_attempt": successes / len(attempts),
                "collision_rate": crashes / len(completed) if completed else None,
                "mean_position_error_m": fmean(r["position_error_m"] for r in completed)
                if completed
                else None,
                "mean_heading_error_degrees": fmean(r["heading_error_degrees"] for r in completed)
                if completed
                else None,
                "mean_path_length_m": fmean(r["path_length_m"] for r in completed)
                if completed
                else None,
                "mean_simulated_seconds": fmean(r["simulated_seconds"] for r in completed)
                if completed
                else None,
                "scenario_hashes": ";".join(sorted({r["scenario_hash"] for r in attempts})),
            }
        )
    return result


def matched_metrics(rows: list[dict]) -> list[dict]:
    """Compare only scenarios attempted by every controller/participant in a task."""
    tasks = defaultdict(list)
    for row in rows:
        tasks[(row["level"], row["task_hash"])].append(row)
    matched = []
    for attempts in tasks.values():
        scenarios = defaultdict(set)
        for row in attempts:
            scenarios[(row["participant"], row["controller"])].add(row["scenario_hash"])
        common = set.intersection(*scenarios.values())
        matched.extend(row for row in attempts if row["scenario_hash"] in common)
    return aggregate_metrics(matched)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_report(episodes: list[dict], output: Path) -> list[dict]:
    if not episodes:
        raise ValueError("no episodes to analyze")
    output.mkdir(parents=True, exist_ok=True)
    rows = [episode_metrics(episode) for episode in episodes]
    summary = aggregate_metrics(rows)
    write_csv(output / "episodes.csv", rows)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "matched_summary.csv", matched_metrics(rows))
    (output / "report.json").write_text(
        json.dumps(
            {"schema_version": 1, "summary": summary, "matched_summary": matched_metrics(rows)},
            indent=2,
        ),
        encoding="utf-8",
    )
    figure = Figure(figsize=(9, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for episode in episodes[:12]:
        header = episode["header"]
        poses = np.asarray([header["pose"], *[step["pose"] for step in episode["steps"]]])
        axis.plot(
            poses[:, 0],
            poses[:, 1],
            label=f"{header['participant']} / {header['scenario_id']} / {episode['reason']}",
        )
        axis.scatter(*header["goal"][:2], marker="x", color="black")
    axis.set(xlabel="x (m)", ylabel="y (m)", title="Recorded trajectories (first 12 attempts)")
    axis.set_aspect("equal", adjustable="datalim")
    axis.invert_yaxis()
    axis.grid(alpha=0.3)
    axis.legend(fontsize=7, loc="best")
    figure.savefig(output / "trajectories.png", dpi=160)
    figure = Figure(figsize=(10, 4), layout="constrained")
    FigureCanvasAgg(figure)
    success_axis, error_axis = figure.subplots(1, 2)
    labels = [
        f"{s['participant']}\n{s['controller']} / {s['level']}\n{s['task_hash'][:6]}"
        for s in summary
    ]
    success_axis.bar(labels, [s["success_per_attempt"] for s in summary])
    success_axis.set(
        ylim=(0, 1),
        ylabel="Successes / all attempts",
        title="Descriptive rates; scenario sets may differ",
    )
    for index, group in enumerate(summary):
        values = [
            r["position_error_m"]
            for r in rows
            if (r["participant"], r["controller"], r["level"], r["task_hash"])
            == (group["participant"], group["controller"], group["level"], group["task_hash"])
        ]
        error_axis.scatter([index] * len(values), values)
    error_axis.set(
        xticks=range(len(labels)),
        xticklabels=labels,
        ylabel="Final position error (m)",
        title="Every recorded attempt",
    )
    for axis in (success_axis, error_axis):
        axis.tick_params(axis="x", labelsize=7)
        axis.grid(axis="y", alpha=0.3)
    figure.savefig(output / "baseline_comparison.png", dpi=160)
    return summary
