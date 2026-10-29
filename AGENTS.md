# AGENTS.md

## Project

Week-long course project: a deep RL agent that parks a car in HighwayEnv's parking simulator.
Compare PPO, SAC and DDPG (the proposal's "DPO", issue #16); study reward shaping, curriculum
learning and environment randomization; evaluate success rate, collision rate, final position/heading error, trajectory
efficiency and robustness to sensor noise. Milestones and issue numbers are in `README.md` and
`docs/plan.md`.

## How to write code here

- **Keep it minimal.** Write the smallest working code for the issue at hand. No speculative
  abstractions, plugin systems, base classes or config options nobody asked for. Use
  Stable-Baselines3 algorithms, callbacks and wrappers instead of reimplementing them.
- **Comment sparingly.** A one-line docstring where the purpose isn't obvious; comments only
  for non-obvious reasons. Don't restate what the code does.
- Tests should cover behaviour that matters (spaces, reproducibility, reward/success logic),
  not every helper.

## Commands

All tasks run through uv + poethepoet (`pyproject.toml` `[tool.poe.tasks]`):

```bash
uv sync                                  # install locked deps into .venv (Python 3.14)
uv run poe ci                            # lint + tests + headless env smoke test; run before pushing
uv run poe test                          # pytest only
uv run pytest tests/test_environment.py::test_same_seed_reproduces_rollout   # single test
uv run poe lint / uv run poe format      # ruff check+format (line length 100)
uv run poe check-env                     # headless random-action episodes
uv run poe sim [--demo] [--parked 10] [--trees 5]   # interactive pygame viewer
uv run poe train --algo ppo --seed 0     # ppo|sac|ddpg -> results/models/ppo-seed0, results/logs
uv run poe evaluate --run results/models/ppo-seed0   # CSVs in <run>/evaluation
uv run poe evaluate --run results/models/ppo-seed0 --set vehicles_count=10   # unseen scenarios
uv run poe evaluate --run results/models/ppo-seed0 --termination stable   # loose/strict/stable from one rollout, <run>/evaluation-stable
uv run poe watch --run results/models/ppo-seed0 [--gif]  # play it in a window, or GIFs in results/videos
```

Add dependencies with `uv add` and commit `pyproject.toml` and `uv.lock` together. Don't bump
versions between runs that will be compared.

## Architecture

- `src/autonomous_parking/environments/parking_env.py`: `RobustParkingEnv` subclasses
  HighwayEnv's `ParkingEnv` and is registered with Gymnasium as `RobustParking-v0` on import of
  `autonomous_parking.environments`. Its docstring lists the override points: rewards
  (`compute_reward`/`_reward`), success and termination (`_is_success`/`_is_terminated`/
  `_is_truncated`), randomization and curriculum (`_create_vehicles`/`_create_road` + new
  `default_config` keys), observations (`observation` config/`define_spaces`), sensor noise
  (`reset`/`step`), metrics (`_info`).
- **`RobustParkingEnv()` with no config must stay identical to `parking-v0`.** Tests check
  this. Every new feature is an opt-in config key whose default leaves the baseline unchanged.
- `configs/environment.yaml` holds environment settings only (HighwayEnv config keys, written
  out explicitly). `observation.features` is a `{feature: scale}` mapping that
  `expand_feature_scales` turns into HighwayEnv's parallel `features`/`scales` lists. Algorithm
  hyperparameters go in their own files under `configs/`, so all algorithms share one environment.
- Nothing algorithm-specific may go into the environment; it belongs under `agents/`.
- `training/train.py` and `evaluation/evaluate.py` are the shared pipeline every algorithm runs
  through: SB3 model + `Monitor`, `run.yaml` with seed, commit and both configs, deterministic
  evaluation on fixed seeds into `<run>/evaluation/{episodes,summary}.csv`.
  `evaluate --set KEY=VALUE` changes environment keys for unseen scenarios and writes to
  `<run>/evaluation-KEY=VALUE/`. It accepts only keys in `environment.yaml` or the run's
  config, so list every new opt-in key there.
- All environment randomness must come from `self.np_random` so `reset(seed=...)` reproduces a
  scenario.
- Outputs go under `results/{models,logs,figures,videos}`. Git ignores their contents.

## Simulator facts that matter (details in `docs/environment.md`)

- Observation: goal-conditioned `Dict` (`observation`, `achieved_goal`, `desired_goal`), each 6
  features `[x, y, vx, vy, cos_h, sin_h]` scaled by `[100, 100, 5, 5, 1, 1]`. Walls, parked
  cars and trees are **not** observed unless the opt-in `observation.proximity` is set (#9). Bounds are infinite.
  The opt-in `observation_noise` (#19) adds Gaussian noise, a fraction of each feature's
  scale, to the car's state and LiDAR as the policy sees them; reward and success use the true state.
- Action: `Box(-1, 1, (2,))` = [acceleration ±5 m/s², steering ±45°]. Policy runs at 5 Hz,
  physics at 15 Hz.
- Reward: `-(w · |achieved - desired|) ** 0.5` with `w = [1, 0.3, 0, 0, 0.02, 0.02]`, plus
  `collision_reward` (-5) while crashed. `compute_reward` includes that term only with
  `collision_in_compute_reward` (on in `environment.yaml`), which HER needs. Success ignores
  speed and is loose (issue #10).
- Parked vehicles come from `vehicles_count`, not `parking-parked-v0` (which takes no config).
  Trees (2 m static `Obstacle`s, kept out of the goal's approach) come from the opt-in `trees_count`.

## Environment gotchas

- Use `pygame-ce`, never add `pygame` (no 3.14 build, clashes with `pygame-ce`).
- PyTorch is CPU-only by default. SB3 2.9.0 doesn't officially list Python 3.14 but works; the
  fallback is 3.13.

## Git workflow (CONTRIBUTING.md)

Every change starts from a GitHub issue and goes on a `feature/<short-name>` branch from `main`.
Commit subjects end with the issue number, e.g. `Add stricter success check (#10)`. PRs go into `main`
with `Closes #N`, need a teammate's review, and are merged with a merge commit, not squashed.
Never push directly to `main`.
