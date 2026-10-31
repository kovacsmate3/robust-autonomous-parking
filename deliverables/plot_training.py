"""Training-success figure of the final report and slides.

``uv run python deliverables/plot_training.py <out.png>`` reads the monitor CSVs of the obstacle
and noise-in-training families (3 seeds each) under results/models, from the models-final release.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = Path("results/models")
OUT = Path(sys.argv[1])
BIN = 10_000
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"


def curve(family):
    """Per-seed success rate per 10k-step bin, as a (seeds x bins) array, and bin centres."""
    rates = []
    for seed in range(3):
        run = MODELS / f"{family}-seed{seed}"
        d = pd.read_csv(next(run.glob("*.monitor.csv")), skiprows=1)
        bins = (d.l.cumsum() // BIN).astype(int)
        rates.append(d.is_success.astype(float).groupby(bins).mean())
    n = min(len(r) for r in rates)
    return np.array([r.values[:n] for r in rates]), (np.arange(n) + 0.5) * BIN / 1000


def panel(ax, title, series):
    for family, label, color, dash in series:
        y, x = curve(family)
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.12, linewidth=0)
        ax.plot(x, y.mean(0), color=color, linewidth=2, linestyle=dash, label=label)
        ax.annotate(
            label,
            (x[-1], y.mean(0)[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK,
        )
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel("environment steps (thousands)", fontsize=8, color=MUTED)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.legend(frameon=False, fontsize=8, loc="upper left")


fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), facecolor=SURFACE)
for ax in axes:
    ax.set_facecolor(SURFACE)
panel(
    axes[0],
    "Trained among 10 cars + 5 trees (LiDAR, strict check)",
    [
        ("sac-her-obstacles-strict-150k", "SAC+HER", BLUE, "-"),
        ("ddpg-her-obstacles-strict-150k", "DDPG+HER", ORANGE, "--"),
    ],
)
panel(
    axes[1],
    "SAC+HER, strict scene: position noise in training",
    [
        ("sac-her-strict", "no noise", BLUE, "-"),
        ("sac-her-strict-noise005-100k", "0.5 m", ORANGE, "--"),
        ("sac-her-strict-noise01-100k", "1 m", AQUA, "-."),
        ("sac-her-strict-noise", "2 m", YELLOW, ":"),
    ],
)
axes[0].set_ylabel(
    "training success rate\n(mean, band = min\u2013max of 3 seeds)", fontsize=8, color=MUTED
)
for ax in axes:
    ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
fig.tight_layout()
fig.savefig(OUT, dpi=200, facecolor=SURFACE)
print(OUT)
