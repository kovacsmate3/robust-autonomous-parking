# Final deliverables (#30)

The submission is one ZIP (at most 50 MB) with the code, a two-page `report.pdf` and the
`slides.pdf`; `scripts/build_deliverable.py` packs it from this folder. [AUDIT.md](AUDIT.md)
is the audit of the v1 submission that this version replaces.

| Path | Content |
| --- | --- |
| `report/report.tex` → `report.pdf` | the report (article, A4, 10 pt, 2 pages) |
| `slides/slides.tex` → `slides.pdf` | the defence slides (Beamer 16:9; 14 slides + 8 backup slides after "Questions") |
| `figures/` | figures made by `scripts/plot_deliverables.py` and `scripts/make_keyframes.py` from the laptop's results tree, plus `training_obstacles_noise.png` from `feature/final` (adorjannm's `models-final` runs, not in the laptop's tree) |
| `media/stable/` | GIFs and trajectory CSVs rendered by `scripts/render_rollouts.py` under the stable protocol |
| `media/trained/` | the 30 `poe watch --gif` GIFs of `results/videos/` |
| `media/comparison-seed*.gif` | side-by-side GIFs from `scripts/make_keyframes.py` |
| `zip-README.md` | the README that goes into the ZIP |
| `plot_training.py` | draws `training_obstacles_noise.png` from the `models-final` runs (adorjannm's script of PR #71; needs those runs under `results/models/`) |

The figures the two documents share with `poe report` (`success_by_definition.png`,
`heldout_scenes.png`, `noise.png`, `final_errors.png`, `learning_curves_*.png`,
`environment-start.png`) are read from `docs/figures/` unchanged (PRs #67 and #69).

Every number in both documents comes from `docs/research-questions.md`, `docs/results.md`
and `docs/results-generated.md` (PRs #61 and #67) and, for the primary sets' held-out, noise,
obstacle and noise-in-training results, from the section "Final runs" of `docs/results.md`
(PR #71, the `models-final` release). Nothing was re-trained or re-evaluated: the figure scripts read the
per-episode CSVs and monitor files of the existing runs, and `render_rollouts.py` only replays
saved models to draw them.

## Build

```bash
# 1. GIFs and trajectories of the agents under the stable protocol (one model at a time)
uv run python scripts/render_rollouts.py --run results/models/ppo-3m-seed0 --label ppo-3m --episodes 8
uv run python scripts/render_rollouts.py --run results/release-models/sac-her-seed0 --label sac-her --episodes 8
uv run python scripts/render_rollouts.py --run results/adorjan-models/sac-her-strict-seed0 --label sac-her-strict --episodes 8
# ... sac-plain, ddpg-her, ddpg-plain, sac-plain-strict, sac-her-random-start (--set random_start=False), sac-her-strict-laptop

# 2. Key-frame strips, lot frames and comparison GIFs
uv run python scripts/make_keyframes.py --seed 1000000 --seed 1000003 --seed 1000001
uv run python scripts/make_keyframes.py --seed 1000003 --models ppo-3m,sac-her,sac-plain,ddpg-her,ddpg-plain,sac-her-strict --suffix=-all --no-gif
uv run python scripts/make_keyframes.py --seed 1000002 --models ppo-3m,sac-her,sac-plain,ddpg-her,ddpg-plain,sac-her-strict --suffix=-all

# 3. Plots from the evaluation CSVs and monitor files
uv run python scripts/plot_deliverables.py --results results --output deliverables/figures

# 4. PDFs (Tectonic 0.17; pdfLaTeX works too), from each document's own folder
(cd deliverables/report && tectonic -X compile report.tex && mv report.pdf ..)
(cd deliverables/slides && tectonic -X compile slides.tex && mv slides.pdf ..)

# 5. Page count and a look at every page (no pdfinfo / pdftoppm needed)
uvx --from pymupdf python -c "import pymupdf; print(pymupdf.open('deliverables/report.pdf').page_count)"

# 6. The ZIP (refuses anything over 50 MB), then test it
uv run python scripts/build_deliverable.py --output dist/EIENAP9-parking-deliverable.zip
```

The report must stay at two pages. The slide footer carries the course and the semester
("EIENAP9 – Introduction to Reinforcement Learning · Autumn semester 2026/27") and `n / N`,
where `N` counts the main slides only.
