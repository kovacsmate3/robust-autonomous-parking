# Robust Autonomous Parking with Deep Reinforcement Learning

This repository is a mirror of a three-person course project for Introduction to Reinforcement
Learning (EIENAP9) at Université Côte d'Azur, October 2026, by Adorján Nagy-Mohos, Sándor Baranyi
and Máté Kovács. The code and documents are released under the MIT License (see `LICENSE`).

An agent learns to park a car in [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv)'s
parking simulator. We compare PPO, SAC and DDPG, and study reward shaping, curriculum learning,
obstacles, unseen parking situations and sensor noise.

## About this mirror

- `main` carries the team's full history. Two e-mail addresses on the commits were replaced with
  their owners' GitHub no-reply addresses, so the commit IDs differ from the team's repository;
  [docs/commit-ids.md](docs/commit-ids.md) maps the IDs quoted in the documents to the ones
  here. The files, the messages, the names and the dates are as they were. The tag `submission`
  marks the state that was handed in; the commits after it add the licence, this README and
  that table, and point the release links to this repository.
- The team's own repository is private. Numbers such as `(#15)` in commit subjects and in the
  documents are its issues and pull requests, and the links to them in `docs/` do not open from
  here.
- The trained models are in this repository's [releases](https://github.com/kovacsmate3/robust-autonomous-parking/releases):
  8 releases with 17 files (models, evaluations, training logs and the two handed-in zips),
  copied unchanged from the team's repository. The results they produced are recorded in
  [docs/results.md](docs/results.md).

## What is in it

- **`RobustParkingEnv`**, our environment class on top of HighwayEnv's `parking-v0`. Without a
  config it behaves exactly like `parking-v0`, and a test checks this. Every feature is an
  opt-in config key: parked cars and trees, a LiDAR-style proximity observation, random starts,
  Gaussian noise on what the policy sees, reward variants and a stricter success check.
  [docs/environment.md](docs/environment.md) describes how the simulator behaves.
- **One training and evaluation pipeline** for PPO, SAC and DDPG from
  [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3), SAC and DDPG with and without
  Hindsight Experience Replay (HER). Each run records its seed, commit and both configs, and is
  evaluated deterministically on the same 100 test seeds.
- **Human demonstrations and behavioural cloning:** a recording game with shared easy, medium
  and hard scenarios, replay verification, human baseline reports and a trainable policy. See
  [docs/human-demonstrations.md](docs/human-demonstrations.md).
- **`poe report`**, which regenerates the result tables and figures from the run folders. Its
  output is [docs/results-generated.md](docs/results-generated.md).

Reference paper:
[Automated Parking Trajectory Generation Using Deep Reinforcement Learning](https://arxiv.org/pdf/2504.21071).
The proposal named "DPO" as the third algorithm; the team settled on DDPG.

## Results

Every number below is from [docs/results.md](docs/results.md), which records each set of runs
with its commit and command. Rates are over the 100 fixed test episodes, as the mean ± standard
deviation of 3 training seeds.

**The success definition decides the winner.** HighwayEnv's own check ignores speed, so a car
that drives through the spot counts as parked. By that check, in the empty lot:

| Model | Training steps | Success |
| --- | --- | --- |
| PPO, tuned | 3 000 000 | 96.3 ± 2.3% |
| SAC+HER | 50 000 | 92.7 ± 3.2% |
| SAC | 50 000 | 91.3 ± 8.1% |
| DDPG | 50 000 | 80.3 ± 5.5% |
| DDPG+HER | 50 000 | 75.0 ± 19.5% |

With a strict check (within 1 m and 10° of the spot centre, at 0.5 m/s or less) the tuned PPO
parks in none of its 300 test episodes: it crosses the spot at about 9 to 10 m/s and hits the
wall behind it. SAC+HER models retrained with the same config park in 53.3 ± 28.0%.

**A reward that asks for a stop.** The strict scene (`configs/environment_strict.yaml`) weights
speed in the reward and counts a success only on the strict check. Trained there and judged on
a park held for one second, SAC+HER parks in 73.0% of the test episodes (76, 68 and 75% per
seed) with 4.3% collisions. Plain SAC reaches 17.7%, DDPG+HER 15.0%, PPO 6.0% and DDPG 5.7%.

**Sensor noise.** The empty-lot models were evaluated with Gaussian noise on what the policy
sees, without retraining, by HighwayEnv's check. Up to 1 m of position noise costs SAC and DDPG
nothing and the tuned PPO about 10 points (96.3% to 85.7%). At 5 m SAC+HER falls from
92.7 ± 3.2% to 29.7 ± 1.5%, and no algorithm stays above 32.3%. Training with noise did not
help: SAC+HER trained on the strict scene with 0.5 m of noise parks stably in 19.0% of the
episodes on that scene, against 73.0% without noise.

**Obstacles.** Retraining among 10 parked cars and 5 trees for 50 000 steps was worse than not
retraining. By HighwayEnv's check the retrained SAC+HER parks in 17.0 ± 28.6%, against
65.3 ± 3.2% for the empty-lot SAC+HER models on the same scene, which cannot see the obstacles.
In the final runs (the strict scene with obstacles, 150 000 steps) SAC+HER parks stably in 58.0%
(78, 28 and 68% per seed), level with the strict empty-lot SAC+HER placed among the same
obstacles (55.3%).

**Reward variants.** Neither a success bonus (69.7 ± 6.0%) nor a larger heading weight
(87.7 ± 6.4%) beat SAC+HER with the unchanged reward (91.0 ± 4.9% over six runs), so the
defaults stayed.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from a clean checkout:

```bash
uv sync
uv run pytest
uv run python scripts/check_environment.py
uv run python scripts/inspect_parking_env.py
```

`uv sync` creates `.venv` with the exact versions from `uv.lock`, and downloads Python 3.14
if it is not installed.

The last command opens the simulation window. Drive with the arrow keys, press `R` to reset
and `Esc` to quit. Add `--demo` for a scripted run that checks forward, steering, braking and
reverse by itself, `--parked 10` to add parked vehicles and `--trees 5` to plant trees.

## Commands

The same commands work on Windows, Linux and in CI:

| Command | What it does |
| --- | --- |
| `uv run poe test` | Run the tests |
| `uv run poe lint` | Check linting and formatting with ruff |
| `uv run poe format` | Format the code and apply safe lint fixes |
| `uv run poe check-env` | Headless smoke test of the environment |
| `uv run poe sim` | Open the simulation window (`uv run poe sim --demo` for the scripted run) |
| `uv run poe collect --participant mate --level easy` | Record keyboard-controlled parking trials |
| `uv run poe analyze --data results/demonstrations --replay` | Verify recordings and generate reports |
| `uv run poe train-bc --data results/demonstrations` | Train BC from successful human trials |
| `uv run poe evaluate-bc --model results/models/bc.pt` | Evaluate BC with held-out seeds |
| `uv run poe train --algo ppo --seed 0` | Train PPO, SAC or DDPG into `results/models/ppo-seed0`, TensorBoard logs in `results/logs` |
| `uv run poe evaluate --run results/models/ppo-seed0` | Deterministic evaluation on 100 fixed seeds; CSVs in `<run>/evaluation` |
| `uv run poe evaluate --run results/models/ppo-seed0 --set vehicles_count=10` | The same with environment keys changed, for scenarios not seen in training; CSVs in `<run>/evaluation-vehicles_count=10` |
| `uv run poe evaluate --run results/models/ppo-seed0 --termination stable` | Loose, strict and stable success from one rollout; CSVs in `<run>/evaluation-stable` |
| `uv run poe train --algo sac --env-config configs/environment_strict.yaml --checkpoint-every 10000` | Train on the strict empty-lot scene (#54; `environment_obstacles_strict.yaml` adds obstacles), saving a checkpoint to `<run>/checkpoints/` every 10 000 steps |
| `uv run poe train --algo sac --init results/models/sac-her-seed0 --name sac-her-tuned-seed0` | Fine-tune a saved run (or a checkpoint `.zip`) instead of starting from scratch |
| `uv run poe train --algo sac --curriculum configs/curriculum.yaml` | Train with fewer trees first; stages in `configs/curriculum.yaml` |
| `scripts/train_obstacles.sh [--gpu]` | Train and evaluate all five algorithms, 3 seeds each, with parked cars, trees and LiDAR (#49); `ENV_CONFIG`, `CURRICULUM` and `PPO_TIMESTEPS` (default 200 000, since `configs/ppo.yaml` takes 3M steps) change the scene, curriculum and PPO budget |
| `uv run poe watch --run results/models/ppo-seed0` | Watch the trained agent on 5 test seeds; `--gif` saves them to `results/videos` instead |
| `uv run poe report` | Regenerate every results table and figure from the run folders |
| `uv run poe ci` | Lint, tests and smoke test; run this before pushing |
| `uv run poe install-hooks` | Run `poe ci` automatically before every `git push` |

`poe evaluate` and `poe watch` need a trained run. Unzip one of the model zips from the
[releases](https://github.com/kovacsmate3/robust-autonomous-parking/releases) in the
repository root to get `results/models/<run>/`, or train one:
`uv run poe train --algo sac --seed 0 --name sac-her-seed0` trains SAC+HER for 50 000 steps in
the empty lot; the team's six SAC runs, in parallel, took about four hours on a CPU.

GitHub Actions runs lint and tests on Linux for every pull request and push to `main`.

## Who did what

Every commit keeps its author, so the history shows this in detail. In short:

- **Máté Kovács:** the project foundation (uv set-up, `RobustParkingEnv`, its tests and the
  simulator documentation); human demonstrations and the behavioural-cloning baseline; PPO
  tuning; the reward variants; observation noise and the sensor-noise sweep; the strict scenes
  as configs, fine-tuning from a saved model, and checkpoints that resume with the replay
  buffer; the loose, strict and stable success definitions; and `poe report`.
- **Adorján Nagy-Mohos and Sándor Baranyi:** the shared training and evaluation pipeline; the
  proximity observation, the success conditions and the start randomization; baseline PPO, and
  SAC and DDPG with and without HER; trees, the obstacle scene, its retraining and the
  curriculum; watching agents and saving GIFs; CI; the final obstacle and noise runs; and the
  report and slides that were handed in (`deliverables/`).

## Architecture

```text
src/autonomous_parking/
    environments/   RobustParkingEnv; the only place that knows about the simulator
    agents/         PPO, SAC and DDPG; nothing here may leak into the environment
    training/       training entry points
    evaluation/     metrics, held-out evaluation, success definitions and the report
    data/           human demonstrations and the shared benchmark scenarios
    utils/          shared helpers, such as config loading
configs/            environment.yaml, shared by ppo.yaml, sac.yaml and ddpg.yaml
scripts/            runnable checks and tools
tests/              pytest tests
results/            models, logs, figures and videos; contents are ignored by Git
docs/               environment description, results and the first milestone's plan
deliverables/       the report and slides that were handed in
```

Environment settings live in `configs/environment.yaml` and are kept separate from algorithm
settings, so that all three algorithms run on the same environment.

```python
from autonomous_parking.environments import RobustParkingEnv
from autonomous_parking.utils.config import load_config

env = RobustParkingEnv(load_config("configs/environment.yaml"))
observation, info = env.reset(seed=42)  # the same seed gives the same scenario
```

## Technical decisions

- **Python 3.14 works without compatibility problems.** Checked on CPython 3.14.3 with the
  versions below: all tests pass, the Gymnasium and Stable-Baselines3 environment checkers
  pass, and short PPO and SAC runs complete.

  | Package | Version |
  | --- | --- |
  | gymnasium | 1.4.0 |
  | highway-env | 1.12.1 |
  | stable-baselines3 | 2.9.0 |
  | torch | 2.14.1 |
  | numpy | 2.5.3 |
  | pandas | 3.0.6 |
  | matplotlib | 3.11.2 |
  | pygame-ce | 2.5.8 |
  | tensorboard | 2.21.0 |

- **Stable-Baselines3 2.9.0 does not list Python 3.14 as supported**, although it installs and
  passed every check above. Report anything odd you see from it.
- **`pygame-ce`, not `pygame`.** HighwayEnv depends on `pygame-ce`. Both provide the same
  `pygame` module and `pygame` has no Python 3.14 build, so never add `pygame`.
- **PyTorch is CPU-only.** The CPU build keeps installs small and is enough for the current
  low-dimensional observation. To use a GPU, point the `torch` source in `pyproject.toml` at a
  CUDA index as described in the [uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/)
  and run `uv lock`.
- **`RobustParkingEnv()` without a config equals `parking-v0`.** Each project feature is an
  opt-in config key, so the baseline stays available for comparisons.

## How the team worked

See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch, issue and review rules,
[docs/plan.md](docs/plan.md) for the plan behind the first milestone, and
[AGENTS.md](AGENTS.md) for the notes the team kept for its AI coding agents.
