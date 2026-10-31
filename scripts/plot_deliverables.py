"""Figures of the final report and slides, from the recorded evaluations (#30).

``uv run python scripts/plot_deliverables.py --results results --output deliverables/figures``

Reads the per-episode CSVs of the stable-protocol evaluations
(``<run>/evaluation-stable[-KEY=VALUE]/episodes.csv``), the training monitor files (through
``autonomous_parking.evaluation.report``) and the trajectories that
``scripts/render_rollouts.py`` writes; it trains and evaluates nothing, so no table number
changes. Figures (``--only`` picks a subset):

* ``touch_speed.png``: speed at the first loose touch and final speed per family (RQ1).
* ``outcomes.png``: how the stable-protocol rollouts end, per family.
* ``seed_spread.png``: stable success per seed, primary sets against the replications.
* ``learning_curves.png`` (and one PNG per panel): training success per 10k steps on three
  scenes, with family names.
* ``heldout_noise.png``: stable success on the held-out scenes and under sensor noise.
* ``trajectories.png``: top-down paths and speed against distance to the goal of the rendered
  rollouts (``deliverables/media/stable/*.csv``).

Primary sets are adorjannm's runs under ``results/adorjan-models/``; the replications are the
laptop's and a teammate's runs under ``results/models/`` (see docs/research-questions.md).
"""

import argparse
from collections.abc import Iterable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle

from autonomous_parking.evaluation import report

# Hue per algorithm family, fixed; the training scene is carried by the line style.
HUES = {"PPO 3M": "#eb6834", "SAC+HER": "#2a78d6", "SAC": "#eda100", "DDPG+HER": "#6250d6"}
HUES |= {"DDPG": "#e87ba4"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
STYLE = {"baseline": "-", "strict": "--", "random": ":"}
TICKS = {
    "SAC+HER, random starts": "SAC+HER\nrandom\nstarts",
    "SAC+HER, strict scene": "SAC+HER\nstrict\nscene",
    "SAC, strict scene": "SAC\nstrict\nscene",
}


def seeds(group: str, name: str, count: int = 3) -> list[str]:
    return [f"{group}/{name}-seed{seed}" for seed in range(count)]


# label -> (hue family, scene, run directories relative to the results root)
PRIMARY = {
    "PPO 3M": ("PPO 3M", "baseline", seeds("models", "ppo-3m")),
    "SAC+HER": ("SAC+HER", "baseline", seeds("release-models", "sac-her")),
    "SAC": ("SAC", "baseline", seeds("release-models", "sac-plain")),
    "DDPG+HER": ("DDPG+HER", "baseline", seeds("release-models", "ddpg-her")),
    "DDPG": ("DDPG", "baseline", seeds("release-models", "ddpg-plain")),
    "SAC+HER, strict scene": ("SAC+HER", "strict", seeds("adorjan-models", "sac-her-strict")),
    "SAC, strict scene": ("SAC", "strict", seeds("adorjan-models", "sac-plain-strict")),
    "DDPG+HER, strict scene": ("DDPG+HER", "strict", seeds("adorjan-models", "ddpg-her-strict")),
    "DDPG, strict scene": ("DDPG", "strict", seeds("adorjan-models", "ddpg-plain-strict")),
    "SAC+HER, random starts": (
        "SAC+HER",
        "random",
        seeds("adorjan-models", "sac-her-random-start"),
    ),
}
REPLICATION = {
    "SAC+HER, strict scene": [
        "models/sac-her-strict-seed0-c-r1",
        "models/sac-her-strict-seed1",
        "models/sac-her-strict-seed2-d-r2",
    ],
    "SAC, strict scene": [
        "models/sac-plain-strict-seed0-b-r1",
        "models/sac-plain-strict-seed1",
        "models/sac-plain-strict-seed2-d",
    ],
    "DDPG+HER, strict scene": ["models/ddpg-her-strict-seed0"],
    "DDPG, strict scene": ["models/ddpg-plain-strict-seed0"],
    "SAC+HER, random starts": seeds("models", "sac-her-random-start"),
}
MAIN = ["PPO 3M", "SAC+HER", "SAC", "DDPG+HER", "DDPG"]
STRICT = [
    "SAC+HER, strict scene",
    "SAC, strict scene",
    "DDPG+HER, strict scene",
    "DDPG, strict scene",
]
SCENES = {
    "": "training\nscene",
    "-vehicles_count=5": "5 cars",
    "-vehicles_count=10": "10 cars",
    "-trees_count=5": "5 trees",
    "-vehicles_count=10-trees_count=5": "10 cars\n+ 5 trees",
    "-random_start=True": "random\nstart",
    "-random_start=True-vehicles_count=10": "random start\n+ 10 cars",
}
NOISE = {"": "0", "-observation_noise=0.01": "1 m", "-observation_noise=0.02": "2 m"}
NOISE |= {"-observation_noise=0.05": "5 m"}


def hue(label: str) -> str:
    return HUES[PRIMARY[label][0]]


def episodes(results: Path, runs: Iterable[str], folder: str = "evaluation-stable") -> pd.DataFrame:
    """The episodes of every run that has the folder, with a ``run`` column; empty otherwise."""
    frames = []
    for run in runs:
        path = results / run / folder / "episodes.csv"
        if path.is_file():
            frames.append(pd.read_csv(path).assign(run=run))
    return pd.concat(frames) if frames else pd.DataFrame()


def rate(frame: pd.DataFrame, column: str = "success_stable") -> tuple[float, list[float]]:
    """Family mean (%) of a rate and the per-run values."""
    per_run = [100 * group[column].mean() for _, group in frame.groupby("run", sort=True)]
    return float(np.mean(per_run)), per_run


def tidy(ax: plt.Axes, grid: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=0)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(path)


def note(fig: plt.Figure, text: str, y: float = -0.03) -> None:
    fig.text(0.5, y, text, ha="center", fontsize=8, color=MUTED)


# touch_speed.png


def plot_touch_speed(results: Path, output: Path) -> None:
    labels = [*MAIN, "SAC+HER, random starts", "SAC+HER, strict scene", "SAC, strict scene"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)
    rng = np.random.default_rng(0)
    titles = (
        "Speed at the first loose touch (episodes that touch)",
        "Speed at the end of the rollout",
    )
    columns = ("speed_at_first_touch", "final_speed")
    for ax, column, title in zip(axes, columns, titles, strict=True):
        for x, label in enumerate(labels):
            folder = "evaluation-stable" + ("-random_start=False" if "random" in label else "")
            frame = episodes(results, PRIMARY[label][2], folder)
            values = np.clip(frame[column].dropna().to_numpy(), 0, 14)
            jitter = rng.uniform(-0.22, 0.22, len(values))
            ax.scatter(x + jitter, values, s=7, color=hue(label), alpha=0.35, linewidths=0)
            median = float(np.median(values))
            ax.plot([x - 0.3, x + 0.3], [median, median], color=INK, linewidth=1.6)
            ax.annotate(f"{median:.1f}", (x + 0.32, median), fontsize=8, color=INK, va="center")
        ax.axhline(0.5, color=MUTED, linestyle=":", linewidth=1)
        ax.text(-0.45, 0.8, "strict check: 0.5 m/s", fontsize=8, color=MUTED, ha="left")
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        ax.set_ylabel("m/s", color=MUTED, fontsize=9)
        ax.set_ylim(-0.3, 14)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([TICKS.get(label, label) for label in labels], fontsize=8)
        tidy(ax)
    note(
        fig,
        "One dot per test episode (3 seeds x 100 seeds, stable protocol); bar = median. "
        "Random starts: evaluated from the fixed start. Strict scene: primary set.",
        y=-0.06,
    )
    fig.tight_layout()
    save(fig, output / "touch_speed.png")


# outcomes.png

OUTCOMES = (
    ("stable park", "#008300"),
    ("touched, then crashed", "#e34948"),
    ("touched, no stable park (timeout)", "#eda100"),
    ("never touched: crashed", "#9b2f2e"),
    ("never touched: timeout", "#b8b7ae"),
)


def outcome_shares(frame: pd.DataFrame) -> list[float]:
    loose, crash, stable = frame["success_loose"], frame["collision"], frame["success_stable"]
    shares = [
        stable,
        loose & crash,
        loose & ~crash & ~stable,
        ~loose & crash,
        ~loose & ~crash & ~stable,
    ]
    return [100 * share.mean() for share in shares]


def plot_outcomes(results: Path, output: Path) -> None:
    labels = [*MAIN, "SAC+HER, random starts", *STRICT]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for y, label in enumerate(labels):
        folder = "evaluation-stable" + ("-random_start=False" if "random" in label else "")
        shares = outcome_shares(episodes(results, PRIMARY[label][2], folder))
        left = 0.0
        for (name, color), share in zip(OUTCOMES, shares, strict=True):
            ax.barh(y, share, left=left, color=color, height=0.68, edgecolor="white", linewidth=1)
            if share >= 8:
                dark = name == "touched, no stable park (timeout)"
                ax.text(
                    left + share / 2,
                    y,
                    f"{share:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=INK if dark else "white",
                )
            left += share
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of the 300 test episodes per family (stable protocol)", fontsize=9)
    ax.legend(
        handles=[Patch(color=color, label=name) for name, color in OUTCOMES],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    tidy(ax, grid="x")
    fig.tight_layout()
    save(fig, output / "outcomes.png")


# seed_spread.png


def plot_seed_spread(results: Path, output: Path) -> None:
    groups = [(label, "evaluation-stable", label) for label in MAIN + STRICT]
    groups += [
        (
            "SAC+HER, random starts",
            "evaluation-stable-random_start=False",
            "SAC+HER, random starts\n(fixed start)",
        ),
        ("SAC+HER, random starts", "evaluation-stable", "SAC+HER, random starts\n(random starts)"),
    ]
    fig, ax = plt.subplots(figsize=(12, 3.9))
    for x, (label, folder, _tick) in enumerate(groups):
        sets = ((-0.22, PRIMARY[label][2], True), (0.22, REPLICATION.get(label, []), False))
        for offset, runs, filled in sets:
            frame = episodes(results, runs, folder)
            if frame.empty:
                continue
            mean, per_run = rate(frame)
            ax.plot([x + offset - 0.13, x + offset + 0.13], [mean, mean], color=INK, linewidth=1.8)
            ax.scatter(
                [x + offset] * len(per_run),
                per_run,
                s=34,
                facecolors=hue(label) if filled else "white",
                edgecolors=hue(label),
                linewidths=1.5,
                zorder=3,
            )
            ax.annotate(
                f"{mean:.1f}",
                (x + offset + 0.14, mean),
                xytext=(2, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=7.5,
                color=INK,
            )
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([tick.replace(", ", ",\n") for _, _, tick in groups], fontsize=8)
    ax.set_ylabel("stable success (%)", fontsize=9, color=MUTED)
    ax.set_ylim(-3, 100)
    dot = {"marker": "o", "color": INK, "linestyle": ""}
    ax.legend(
        handles=[
            plt.Line2D([], [], markerfacecolor=INK, label="primary set, one dot per seed", **dot),
            plt.Line2D(
                [], [], markerfacecolor="white", label="replication, one dot per seed", **dot
            ),
            plt.Line2D([], [], color=INK, linewidth=1.8, label="family mean"),
        ],
        loc="upper right",
        frameon=False,
        fontsize=8,
    )
    tidy(ax)
    fig.tight_layout()
    save(fig, output / "seed_spread.png")


# learning_curves.png


def curves_by_run(results: Path) -> dict[str, pd.Series]:
    """Training-success curve per run (resumed runs joined to their chain), keyed by run."""
    return {run["run"]: run["curve"] for run in report.read_runs(results)}


def band(ax: plt.Axes, curves: list[pd.Series], color: str, linestyle: str, label: str) -> None:
    table = pd.concat(curves, axis=1).dropna()
    low, high = table.min(axis=1), table.max(axis=1)
    ax.fill_between(table.index, low, high, color=color, alpha=0.13, linewidth=0)
    ax.plot(table.index, table.mean(axis=1), color=color, ls=linestyle, linewidth=2, label=label)


def ticks(ax: plt.Axes, log: bool) -> None:
    """Step axis: logarithmic up to 3M for the PPO budget, linear to 50k otherwise."""
    if log:
        ax.set_xscale("log")
        ax.set_xlim(8_000, 3_200_000)
        ax.set_xticks([10_000, 50_000, 200_000, 1_000_000, 3_000_000])
        ax.set_xticklabels(["10k", "50k", "200k", "1M", "3M"])
    else:
        ax.set_xlim(0, 52_000)
        ax.set_xticks([10_000, 20_000, 30_000, 40_000, 50_000])
        ax.set_xticklabels(["10k", "20k", "30k", "40k", "50k"])


def curve_panels() -> list[tuple[str, list[tuple[str, list[str], str, str]], bool]]:
    """(title, [(hue family, runs, line style, legend)], log axis) per panel."""
    strict = [
        (label, PRIMARY[label][2], "-", label.split(",")[0] + ", primary") for label in STRICT
    ]
    strict.append(
        (
            "SAC+HER, strict scene",
            REPLICATION["SAC+HER, strict scene"],
            "--",
            "SAC+HER, laptop replication",
        )
    )
    random = [
        (
            "SAC+HER, random starts",
            PRIMARY["SAC+HER, random starts"][2],
            "-",
            "SAC+HER, random starts, primary",
        ),
        (
            "SAC+HER, random starts",
            REPLICATION["SAC+HER, random starts"],
            "--",
            "the same, teammate's replication",
        ),
        ("SAC+HER", PRIMARY["SAC+HER"][2], ":", "SAC+HER, fixed start (reference)"),
    ]
    return [
        (
            "Empty lot, loose check (training scene of RQ1)",
            [(label, PRIMARY[label][2], "-", label) for label in MAIN],
            True,
        ),
        ("Strict scene (its own strict check)", strict, False),
        ("Random starts, loose check", random, False),
    ]


def draw_curves(ax: plt.Axes, curves: dict, panel: tuple, xlabel: str) -> None:
    title, series, log = panel
    for label, runs, linestyle, legend in series:
        selected = [curves[run] for run in runs if run in curves and len(curves[run])]
        if selected:
            band(ax, selected, hue(label), linestyle, legend)
    ax.set_title(title, fontsize=10, loc="left", color=INK)
    ax.set_ylim(0, 1)
    ax.set_ylabel("training success per 10k steps", fontsize=9, color=MUTED)
    ticks(ax, log)
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    tidy(ax)


def plot_learning_curves(results: Path, output: Path) -> None:
    curves = curves_by_run(results)
    panels = curve_panels()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, panel in zip(axes, panels, strict=True):
        draw_curves(ax, curves, panel, "environment steps")
    note(fig, "Line = mean over seeds, band = min to max.")
    fig.tight_layout()
    save(fig, output / "learning_curves.png")
    # The same three panels one by one, for the slides.
    for name, panel in zip(("empty_lot", "strict", "random_start"), panels, strict=True):
        single, ax = plt.subplots(figsize=(5.4, 3.9))
        draw_curves(ax, curves, panel, "environment steps (mean over seeds, band = min to max)")
        single.tight_layout()
        save(single, output / f"learning_curves_{name}.png")


# heldout_noise.png


def plot_heldout_noise(results: Path, output: Path) -> None:
    series = [(label, PRIMARY[label][2], "-", label) for label in MAIN]
    series.append(
        (
            "SAC+HER, strict scene",
            REPLICATION["SAC+HER, strict scene"],
            "--",
            "SAC+HER, strict scene (laptop replication)",
        )
    )
    titles = (
        "Stable success on scenes never seen in training",
        "Stable success under Gaussian position noise",
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={"width_ratios": [7, 4]})
    for ax, folders, title in zip(axes, (SCENES, NOISE), titles, strict=True):
        for label, runs, linestyle, legend in series:
            means, lows, highs = [], [], []
            for suffix in folders:
                mean, per_run = rate(episodes(results, runs, "evaluation-stable" + suffix))
                means.append(mean)
                lows.append(min(per_run))
                highs.append(max(per_run))
            x = np.arange(len(folders))
            ax.fill_between(x, lows, highs, color=hue(label), alpha=0.1, linewidth=0)
            ax.plot(x, means, color=hue(label), ls=linestyle, lw=2, marker="o", ms=4, label=legend)
        ax.set_xticks(range(len(folders)))
        ax.set_xticklabels(list(folders.values()), fontsize=8)
        ax.set_ylim(0, 80)
        ax.set_ylabel("stable success (%)", fontsize=9, color=MUTED)
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        tidy(ax)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    note(
        fig,
        "Mean over 3 seeds (band: min to max), 100 test seeds per scene; "
        "the fixed start unless the scene says otherwise.",
    )
    fig.tight_layout()
    save(fig, output / "heldout_noise.png")


# trajectories.png

ROLLOUTS = {
    "ppo-3m": ("PPO 3M", "PPO, 3M steps"),
    "sac-her": ("SAC+HER", "SAC+HER, 50k steps"),
    "sac-her-strict": ("SAC+HER, strict scene", "SAC+HER, strict scene, 50k steps"),
}
END_MARKER = {"collision": "x", "success": "*", "timeout": "o"}


def plot_trajectories(media: Path, output: Path, seeds: Iterable[int]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), gridspec_kw={"height_ratios": [1.3, 1]})
    for column, (label, (family, title)) in enumerate(ROLLOUTS.items()):
        top, bottom = axes[0, column], axes[1, column]
        top.add_patch(Rectangle((-35, -21), 70, 42, fill=False, edgecolor="#c9b400", lw=1.5))
        for seed in seeds:
            path = media / f"{label}-seed{seed}.csv"
            if not path.is_file():
                continue
            trajectory = pd.read_csv(path)
            top.plot(trajectory["x"], trajectory["y"], color=hue(family), lw=1.3, alpha=0.8)
            goal = trajectory.iloc[0]
            top.scatter(goal["goal_x"], goal["goal_y"], marker="s", s=38, fc="none", ec=INK)
            end = trajectory.iloc[-1]
            marker = END_MARKER[end["outcome"]]
            size = 90 if marker == "*" else 48
            top.scatter(end["x"], end["y"], marker=marker, s=size, color=INK, zorder=4, lw=1.2)
            distance = np.hypot(trajectory["x"] - goal["goal_x"], trajectory["y"] - goal["goal_y"])
            bottom.plot(distance, trajectory["speed"], color=hue(family), lw=1.2, alpha=0.8)
        top.scatter(0, 0, marker="o", s=20, color=INK, zorder=4)
        top.set_xlim(-37, 37)
        top.set_ylim(23, -23)
        top.set_aspect("equal")
        top.set_title(title, fontsize=10, loc="left", color=INK)
        top.set_xticks([])
        top.set_yticks([])
        for side in top.spines.values():
            side.set_visible(False)
        bottom.axhline(0.5, color=MUTED, linestyle=":", linewidth=1)
        bottom.axvline(1.0, color=MUTED, linestyle=":", linewidth=1)
        bottom.set_xlim(25, -0.5)
        bottom.set_ylim(0, 13)
        bottom.set_xlabel("distance to the goal (m)", fontsize=9, color=MUTED)
        if column == 0:
            bottom.set_ylabel("speed (m/s)", fontsize=9, color=MUTED)
        tidy(bottom)
    note(
        fig,
        "Top: paths of test seeds 1 000 000 to 1 000 004 from the start (dot) to the goal spot "
        "(square); end of the rollout: x = crash, star = stable park, circle = timeout. "
        "Bottom: speed against distance to the goal; dotted lines are the strict tolerances "
        "(1 m, 0.5 m/s).",
        y=-0.02,
    )
    fig.tight_layout()
    save(fig, output / "trajectories.png")


FIGURES = {
    "touch_speed": lambda a: plot_touch_speed(a.results, a.output),
    "outcomes": lambda a: plot_outcomes(a.results, a.output),
    "seed_spread": lambda a: plot_seed_spread(a.results, a.output),
    "learning_curves": lambda a: plot_learning_curves(a.results, a.output),
    "heldout_noise": lambda a: plot_heldout_noise(a.results, a.output),
    "trajectories": lambda a: plot_trajectories(a.media, a.output, range(1_000_000, 1_000_005)),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--media", type=Path, default=Path("deliverables/media/stable"))
    parser.add_argument("--output", type=Path, default=Path("deliverables/figures"))
    parser.add_argument("--only", nargs="*", choices=sorted(FIGURES), help="default: every figure")
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.titleweight": "bold"})
    for name in args.only or FIGURES:
        FIGURES[name](args)


if __name__ == "__main__":
    main()
