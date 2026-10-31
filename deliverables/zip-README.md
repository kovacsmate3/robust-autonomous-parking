# Robust Autonomous Parking with Deep Reinforcement Learning

EIENAP9 group project: Adorján Nagy-Mohos, Sándor Baranyi, Máté Kovács.

- `report.pdf`: two-page report (what we did, what works)
- `slides.pdf`: presentation slides
- `src/autonomous_parking/`: environment (`RobustParkingEnv` on HighwayEnv's `parking-v0`), training, evaluation
- `configs/`: environment and algorithm settings (PPO, SAC, DDPG; `*_plain` = without HER)
- `scripts/`: environment smoke test, interactive viewer, human demonstrations and behavioural cloning

## Run

Requires [uv](https://docs.astral.sh/uv/). Python 3.14 is installed automatically.

```bash
uv sync
uv run poe check-env                                   # headless smoke test
uv run poe sim --parked 10 --trees 5                   # drive the car yourself (arrow keys)
uv run poe train --algo sac --seed 0                   # SAC+HER, empty lot, 50k steps
uv run poe train --algo sac --seed 0 --env-config configs/environment_strict.yaml --name sac-her-strict-seed0
uv run poe train --algo sac --seed 0 --env-config configs/environment_obstacles_strict.yaml \
  --timesteps 150000 --name sac-her-obstacles-strict-150k-seed0              # cars, trees, LiDAR
uv run poe train --algo sac --seed 0 --env-config configs/environment_strict.yaml \
  --set observation_noise=0.005 --timesteps 100000 --name sac-her-strict-noise005-100k-seed0
uv run poe evaluate --run results/models/sac-her-strict-seed0 --termination stable   # loose / strict / stable success
uv run poe evaluate --run results/models/sac-her-strict-seed0 --termination stable --set observation_noise=0.02
uv run poe watch --run results/models/sac-her-strict-seed0  # watch the trained agent
```

`--algo` is `ppo`, `sac` or `ddpg`; `--algo-config configs/sac_plain.yaml` trains without HER;
`--curriculum configs/curriculum.yaml` adds trees in stages. Results go to `results/models/<run>/`.
