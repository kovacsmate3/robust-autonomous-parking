# Robust Autonomous Parking with Deep Reinforcement Learning

EIENAP9 – Introduction to Reinforcement Learning, Université Côte d'Azur, autumn semester
2026/27. Group project of Adorján Nagy-Mohos, Sándor Baranyi and Máté Kovács:
PPO, SAC and DDPG (with and without HER) on HighwayEnv's `parking-v0`.
Repository: `github.com/adorjannm/EIENAP9-project` (trained models in its `models-*` releases).

## Contents

| Path | What it is |
| --- | --- |
| `report.pdf` | two-page report: what we did, what works (`latex/report/report.tex`) |
| `slides.pdf` | the defence slides, 14 + 8 backup (`latex/slides/slides.tex`) |
| `src/autonomous_parking/` | the environment (`RobustParkingEnv` on `parking-v0`), training, evaluation, the three success definitions, the report script |
| `configs/` | environment scenes (empty lot, strict, obstacles, strict obstacles, curriculum) and algorithm settings (PPO, SAC, DDPG; `*_plain` = without HER) |
| `scripts/` | smoke test, interactive viewer, human demonstrations and behavioural cloning, the obstacle batch, and the figure scripts (`render_rollouts.py`, `make_keyframes.py`, `plot_deliverables.py`, `build_deliverable.py`) |
| `tests/` | the test suite (`uv run poe test`) |
| `COMMIT` | the repository commit this archive was packed from; `poe train` records it in each run's `run.yaml` when there is no git checkout |
| `latex/figures/` | every figure the report and slides include (`poe report` figures and the ones made by the figure scripts) |
| `media/stable/` | GIFs and trajectory CSVs of the trained agents under the stable protocol (the episode goes on past the first touch): PPO 3M, SAC+HER, SAC, DDPG+HER, DDPG, strict-scene SAC+HER (primary and laptop), strict-scene SAC, random-start SAC+HER; test seeds 1 000 000 to 1 000 004 (8 seeds for the three headline models) |
| `media/trained/` | the 30 original `poe watch --gif` GIFs (each run's own termination, camera following the car) |
| `media/comparison-seed*.gif` | the same test scenario played side by side by PPO 3M, SAC+HER and strict-scene SAC+HER (seed 1 000 002: all six families) |

## Run

Requires [uv](https://docs.astral.sh/uv/). Python 3.14 is installed automatically.

```bash
uv sync
uv run poe test                                        # the test suite
uv run poe check-env                                   # headless smoke test
uv run poe sim --parked 10 --trees 5                   # drive the car yourself (arrow keys)
uv run poe train --algo sac --seed 0                   # SAC+HER, empty lot, 50k steps
uv run poe train --algo sac --seed 0 --env-config configs/environment_strict.yaml --name sac-her-strict-seed0
uv run poe train --algo sac --seed 0 --env-config configs/environment_obstacles_strict.yaml \
  --timesteps 150000 --name sac-her-obstacles-strict-150k-seed0              # cars, trees, LiDAR
uv run poe evaluate --run results/models/sac-her-strict-seed0 --termination stable   # loose / strict / stable success
uv run poe evaluate --run results/models/sac-her-strict-seed0 --termination stable --set observation_noise=0.02
uv run poe watch --run results/models/sac-her-strict-seed0  # watch the trained agent
uv run poe report                                      # every table and figure from the run directories
```

`--algo` is `ppo`, `sac` or `ddpg`; `--algo-config configs/sac_plain.yaml` trains without HER;
`--curriculum configs/curriculum.yaml` adds trees in stages. Results go to `results/models/<run>/`.
To evaluate or watch the trained models of the report, unzip a `models-*` release of the
repository into the project root.

## Rebuild the figures and GIFs

With a results tree (the release archives unpacked under `results/`):

```bash
uv run python scripts/render_rollouts.py --run results/models/ppo-3m-seed0 --label ppo-3m --episodes 8
uv run python scripts/make_keyframes.py --seed 1000000 --seed 1000003
uv run python scripts/plot_deliverables.py --results results --output latex/figures
```

The PDFs compile with [Tectonic](https://tectonic-typesetting.github.io/) (or pdfLaTeX) from
their own folder: `cd latex/report && tectonic -X compile report.tex`.
