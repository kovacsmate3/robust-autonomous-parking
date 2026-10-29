# Robust Autonomous Parking with Deep Reinforcement Learning

## Project goal

We train an agent to park a car in simulation with deep reinforcement learning and compare at
least three algorithms: **PPO, SAC and DDPG**. The project studies reward shaping, curriculum
learning, environment randomization, generalization to unseen parking situations and
robustness to sensor noise. The proposal below says "DPO"; the team settled on DDPG
([#16](https://github.com/adorjannm/EIENAP9-project/issues/16)).

Agents will be evaluated on parking success rate, collision rate, final position and
orientation accuracy, trajectory efficiency and robustness to sensor noise.

Reference paper: [Automated Parking Trajectory Generation Using Deep Reinforcement Learning](https://arxiv.org/pdf/2504.21071).

Original proposal:

    We will develop an autonomous parking agent using Deep Reinforcement Learning, comparing at least three algorithms: PPO, SAC, and DPO, in a simulated environment. The project will investigate reward shaping, curriculum learning, and environment randomization to improve parking performance and generalization to unseen situations. The agent will be evaluated using success rate, collision rate, positioning/orientation accuracy, trajectory efficiency, and robustness to sensor noise.


## Current status

The M1 simulation foundation is implemented. A human-demonstration and behavioral-cloning
workflow is now available, and PPO, SAC and DDPG share one training and evaluation pipeline;
tuned training runs are still planned.

What exists:

- `RobustParkingEnv`, our environment class on top of [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv)'s
  parking task. Today it behaves exactly like `parking-v0`; a test checks this.
- A headless smoke test and an interactive 2D viewer.
- Tests for the Gymnasium API, the spaces and seeded reproducibility.
- [docs/environment.md](docs/environment.md), which describes how the simulator behaves.
- [docs/results.md](docs/results.md), which records the evaluation results of trained runs.
- A recording game with shared easy/medium/hard scenarios, replay verification, human baseline
  CSV/PNG reports and a trainable BC policy. See [docs/human-demonstrations.md](docs/human-demonstrations.md).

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
| `uv run poe train --algo sac --env-config configs/environment_strict.yaml --checkpoint-every 10000` | Train on the strict empty-lot scene (#54; `environment_obstacles_strict.yaml` adds obstacles), saving a checkpoint to `<run>/checkpoints/` every 10 000 steps |
| `uv run poe train --algo sac --init results/models/sac-her-seed0 --name sac-her-tuned-seed0` | Fine-tune a saved run (or a checkpoint `.zip`) instead of starting from scratch |
| `uv run poe train --algo sac --curriculum configs/curriculum.yaml` | Train with fewer trees first; stages in `configs/curriculum.yaml` |
| `scripts/train_obstacles.sh [--gpu]` | Train and evaluate all five algorithms, 3 seeds each, with parked cars, trees and LiDAR (#49); `ENV_CONFIG`, `CURRICULUM` and `PPO_TIMESTEPS` (default 200 000, since `configs/ppo.yaml` takes 3M steps) change the scene, curriculum and PPO budget |
| `uv run poe watch --run results/models/ppo-seed0` | Watch the trained agent on 5 test seeds; `--gif` saves them to `results/videos` instead |
| `uv run poe ci` | Lint, tests and smoke test; run this before pushing |
| `uv run poe install-hooks` | Run `poe ci` automatically before every `git push` |

GitHub Actions runs lint and tests on Linux for every pull request and push to `main`.

## Architecture

```text
src/autonomous_parking/
    environments/   RobustParkingEnv; the only place that knows about the simulator
    agents/         PPO, SAC and DDPG; nothing here may leak into the environment
    training/       training entry points
    evaluation/     metrics and held-out evaluation
    utils/          shared helpers, such as config loading
configs/            environment.yaml, shared by ppo.yaml, sac.yaml and ddpg.yaml
scripts/            runnable checks and tools
tests/              pytest tests
results/            models, logs, figures and videos; contents are ignored by Git
docs/               environment description and the milestone plan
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
- **`RobustParkingEnv()` without a config equals `parking-v0`.** Each project feature will be
  an opt-in config key, so the baseline stays available for comparisons.

## Next milestones

Train on the unchanged baseline environment first, then make the task harder.

1. Add the shared training and evaluation pipeline ([#29](https://github.com/adorjannm/EIENAP9-project/issues/29)).
2. Train baseline PPO ([#14](https://github.com/adorjannm/EIENAP9-project/issues/14)).
3. Train SAC ([#15](https://github.com/adorjannm/EIENAP9-project/issues/15)).
4. Train DDPG ([#16](https://github.com/adorjannm/EIENAP9-project/issues/16)).
5. Define success/failure conditions ([#10](https://github.com/adorjannm/EIENAP9-project/issues/10)).
6. Add environment randomization ([#13](https://github.com/adorjannm/EIENAP9-project/issues/13)).
7. Add obstacle observations ([#9](https://github.com/adorjannm/EIENAP9-project/issues/9)).
8. Implement reward variants ([#12](https://github.com/adorjannm/EIENAP9-project/issues/12)).
9. Add curriculum learning ([#17](https://github.com/adorjannm/EIENAP9-project/issues/17)).
10. Add held-out generalization evaluation ([#18](https://github.com/adorjannm/EIENAP9-project/issues/18)).
11. Add sensor-noise robustness experiments ([#19](https://github.com/adorjannm/EIENAP9-project/issues/19)).
12. Compare the algorithms and produce the final results ([#30](https://github.com/adorjannm/EIENAP9-project/issues/30)).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch, issue and review rules, and
[docs/plan.md](docs/plan.md) for the plan behind this milestone.
