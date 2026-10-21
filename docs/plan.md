# Milestone 1 plan: simulation foundation

Written on 2026-10-05. This is the plan the first two pull requests follow, with the reasons
for each decision and the open points the team still has to settle.

## Goal

A clean, reproducible project in which the parking simulation is known to work, so that the
reward, randomization and algorithm work can start from a shared base.

**In scope:** project setup with uv and Python 3.14, `RobustParkingEnv`, smoke-test scripts,
tests, documentation of the simulator, project commands, CI.

**Out of scope:** PPO, SAC and DPO code, training runs, custom rewards, randomization,
curriculum, LiDAR observations, sensor noise and evaluation metrics.

## Decisions

| Decision | Reason |
| --- | --- |
| Python 3.14, managed with uv and a committed `uv.lock` | Everyone and CI get the same versions. Every dependency has a 3.14 build. |
| `RobustParkingEnv` subclasses HighwayEnv's `ParkingEnv` and adds nothing yet | We need our own class for later features, but must first understand the original. |
| `RobustParkingEnv()` without config equals `parking-v0`; each feature is an opt-in config key | The baseline stays available, and features can be switched on one at a time for comparisons. |
| Parked vehicles come from `vehicles_count`, not from `parking-parked-v0` | `parking-parked-v0` accepts neither a config nor a render mode. |
| Environment settings in `configs/environment.yaml`, separate from algorithm settings | All three algorithms must run on the same environment. |
| Continuous action `[acceleration, steering]`, unchanged from HighwayEnv | It already matches the project description and suits PPO, SAC and DPO. |
| `pygame-ce` only, never `pygame` | HighwayEnv uses `pygame-ce`; `pygame` has no Python 3.14 build and would clash with it. |
| CPU-only PyTorch | Small installs and fast CI; the observation is low-dimensional. |
| ruff and poe tasks | One set of commands for Windows, Linux and CI. |
| No Docker | `uv.lock` already makes the environment reproducible. Worth adding when training on a remote server. |
| No Sonar for now | It needs the repository owner to connect the private repository first. |

## Workflow

The rules are in [CONTRIBUTING.md](../CONTRIBUTING.md). In short: every change starts from an
issue, lives on a `feature/<short-name>` branch, and reaches `main` through a pull request
that another teammate approves.

This milestone is delivered as two pull requests into `main`:

1. `feature/project-foundation`: issues #1 to #6.
2. `feature/ci-automation`: issues #7 and #8 (GitHub Actions, Dependabot, pull request
   template). It builds on the first one, so review it second.

## How it was verified

On Windows with CPython 3.14.3:

- `uv sync` from the lockfile.
- All tests pass, including the Gymnasium and Stable-Baselines3 environment checkers.
- `scripts/check_environment.py` completes five random-action episodes without rendering.
- `scripts/inspect_parking_env.py --demo` opens the window and confirms forward motion,
  steering in both directions, braking, reverse and reset. Keyboard mode starts and responds
  to the arrow keys.
- A one-off check, not kept in the repository, ran PPO and SAC from Stable-Baselines3 for a
  few hundred steps each. This was only to confirm that the libraries work together on
  Python 3.14; it is not a training result.

## Open points for the team

Things this milestone found that need a decision later:

1. **DPO is not defined in the reference paper.** Settled on 2026-10-21: we use DDPG. See
   [#16](https://github.com/adorjannm/EIENAP9-project/issues/16).
2. **The agent cannot see obstacles.** The observation holds only the car and the goal, so
   parked vehicles and walls are invisible. See
   [#9](https://github.com/adorjannm/EIENAP9-project/issues/9).
3. **Success is loose and ignores speed.** A car crossing the goal at speed counts as parked,
   and up to 4.8 m of error along the spot is accepted. See
   [#10](https://github.com/adorjannm/EIENAP9-project/issues/10).
4. **The collision penalty is outside `compute_reward`.** This matters if we use Hindsight
   Experience Replay. See [#15](https://github.com/adorjannm/EIENAP9-project/issues/15).
5. **Stable-Baselines3 2.9.0 does not list Python 3.14 as supported.** It passed our checks.
   If it breaks later, the fallback is Python 3.13.
6. **Gymnasium 1.4.0 was released on the day of this setup.** It passed our checks and is
   pinned by `uv.lock`.

Details and measurements are in [environment.md](environment.md).

## Roadmap

| GitHub milestone | Issues |
| --- | --- |
| M1: Simulation foundation | #1 to #7 (#8 dropped) |
| M2: Environment and reward design | #9 observation and action spaces, #10 success and failure conditions, #12 reward variants, #13 environment randomization, #24 human demonstrations and behavioral cloning (done) |
| M3: Algorithms | #29 shared training and evaluation pipeline, #14 baseline PPO, #15 SAC, #16 DDPG |
| M4: Curriculum, generalization and robustness | #17 curriculum learning, #18 held-out generalization evaluation, #19 sensor-noise robustness, #30 final comparison |

Revised on 2026-10-21: M3 comes first. PPO, SAC and DDPG train on the unchanged baseline
environment through #29, and M2 then makes the task harder. #11 (baseline reward) was folded
into #10 and #15. The order to work in is the "Next milestones" list in the README.
