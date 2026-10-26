# Human parking demonstrations and a behavioral-cloning baseline

This workflow records our own simulator for environment testing, a measured human baseline
and imitation learning. It adds no dependency and leaves `RobustParkingEnv()` equal to the
original HighwayEnv task. The collector and BC evaluator use `DemonstrationParkingEnv` with
the same sensing, controls and stricter parking definition.

## Record human trials

Run from the repository root after `uv sync`:

```bash
uv run poe collect --participant mate --level easy
uv run poe collect --participant mate --level medium
uv run poe collect --participant mate --level hard
```

Use a participant alias. Each command records three fixed scenarios from
`configs/human_benchmark.yaml`. Easy has no parked obstacles, medium has five and hard has
ten. The seed, target and obstacle arrangement are repeatable across participants.
Use `--level all` for all nine scenarios, `--episodes N` for a fixed number of scenario runs
(cycling the selected scenarios), or `--benchmark PATH` for a different validated YAML file.
Manual retries are saved as additional attempts and do not advance that scenario count.

The window displays the scenario and parked hold time. Controls:

| Input | Effect |
| --- | --- |
| Up / Down | Accelerate / brake and reverse |
| Left / Right | Steer |
| R | Save this attempt as `reset`, then retry the same scenario |
| N | Save this attempt as `skip`, then move to the next scenario |
| Esc or window close | Save the current attempt and quit |
| Focus loss | Release driving controls |

Arrow controls have normalized magnitude 0.7; opposing keys cancel. Input changes are
applied only at the next 5 Hz decision boundary, then held through all three physics frames.
Rendering events never directly change vehicle controls. This makes the saved action the
action that actually caused the recorded transition.

`--max-steps N` saves a `max_steps` abort if the physical episode has not ended by that point.
Ctrl+C saves an `interrupted` attempt. Starting a new command creates a new session directory;
it never overwrites an existing recording.

## Observation, reward and success

The collection environment turns on the proximity observation from
[`environment.md`](environment.md#proximity-observation-opt-in) with 16 rays and a 60 m range,
unless the config gives its own `observation.proximity`. The `observation` array therefore
holds the six goal features followed by 16 obstacle distances in [0, 1]; `achieved_goal` and
`desired_goal` keep six features. Rays are aligned to world directions, starting at +x. Solid
walls and parked vehicles are observed; the goal landmark is excluded. Default flattened input
size is 34. These are simulator ground-truth sensors, not a real-camera reconstruction.

Success requires all of the following for one continuous simulated second:

- No collision, and all four vehicle corners inside the target parking lane.
- Position error at most 0.75 m and wrapped heading error at most 10 degrees.
- Absolute speed at most 0.2 m/s.

The hold resets immediately when a condition fails. Collision ends the attempt as `crash`;
the configured simulated-time limit ends it as `timeout`. Success, crash and timeout are
physical terminal outcomes. Manual resets, skips and exits are separate abort labels and do
not fabricate Gymnasium termination/truncation flags. Success thresholds can be configured
in the benchmark's `collection` mapping. The inherited distance reward is unchanged, including
its separate collision penalty (from `configs/environment.yaml`: -5, or -500 in recordings made
before #15; each recording keeps its own config); this work does not
introduce HER reward relabeling.

## Files and replay

By default, sessions go under `results/demonstrations/<UTC timestamp>-<unique id>/`:

```text
session.json          participant, controller, benchmark, versions and Git provenance
episode-00000.jsonl   start record, incrementally flushed transitions, end record
episode-00001.jsonl
...
```

Schema version 1 starts each episode with its seed, effective environment config, observation
layout, initial observation, pose, goal and obstacle scene. Each transition contains the before
and after observations, actual normalized action, reward, `terminated`/`truncated`, info and
physical pose `[x, y, heading, speed]`. The footer contains the outcome and transition count.

Observations are copied into the record. Missing footers and incomplete final writes are
treated as interrupted recordings; completed transitions remain usable for inspection.
Malformed complete records, discontinuous observations, out-of-range actions and inconsistent
outcomes are rejected. Dataset/model schema versions are checked on load.

```bash
uv run poe analyze --data results/demonstrations --replay \
  --export results/logs/human-transitions.npz
```

On Windows, put this command on one line. Replay rebuilds the seeded scene and checks every
observation, pose, reward and termination flag within an absolute numerical tolerance of 1e-8.
An upstream dependency change can invalidate replay even though the recorded versions remain
available. Inspect such changes before combining recordings from different environments.

NPZ export contains flattened `observations`, `next_observations`, `actions`, `rewards`,
`terminated`, `truncated`, `episode_ids`, hashed `scenario_ids`, `outcomes`, `controllers`,
`episode_complete` and JSON layout metadata. Load with `np.load(path, allow_pickle=False)`.
Episode boundaries come from `episode_ids`; aborts are not artificial terminal transitions.
Export refuses to overwrite an existing NPZ file. Human data is not automatically injected
into PPO's on-policy rollouts or SAC's replay buffer.

## Human and agent reports

```bash
uv run poe analyze --data results/demonstrations --output results/figures/human-baseline
```

Outputs include:

- `episodes.csv`: simulated duration, return, path length, final position/heading error and speed.
- `summary.csv` and `report.json`: groups by participant, controller, difficulty and task hash.
- `matched_summary.csv`: only seed/config scenarios attempted by every compared group.
- `trajectories.png` and `baseline_comparison.png`: presentation figures, with descriptive rates.

`success_rate` and `collision_rate` use physically completed attempts. `success_per_attempt`
includes aborts and interrupted recordings in its denominator; abort counts are explicit.
No completed attempts means an undefined completed-attempt rate, not zero successes presented
as a complete test. Use the matched CSV for comparisons; the descriptive plot can include
different scenario sets. Report files can be regenerated in the same output directory.

## Train a BC policy

```bash
uv run poe train-bc --data results/demonstrations --epochs 100 --seed 42 \
  --output results/models/bc-mate.pt
```

The default trainer uses only complete successful `keyboard` episodes. Failed, aborted and
interrupted trials remain available for failure analysis but are excluded from expert fitting.
At least two distinct successful scenarios are required. Repeated attempts at the same
seed/configuration stay in one split, even when participants or scenario names differ.

The baseline is a CPU PyTorch MLP: normalized inputs, two 64-unit tanh hidden layers and two
bounded tanh action outputs. It minimizes action MSE with Adam. The feature normalization is
fit on training scenarios only. The best validation checkpoint is selected; the random seed,
split fingerprints, source episodes, controllers and configuration contract are saved.
This is a deterministic BC baseline using the existing PyTorch dependency, rather than an
installation of the optional `imitation` package. See the
[BC explanation](https://imitation.readthedocs.io/en/latest/algorithms/bc.html) for the method.

The command saves the `.pt` model, `.training.csv`, `.training.json` and `.training.png`.
Existing model files are not overwritten. Reload uses `torch.load(..., weights_only=True)`.
Action validation MSE is not a parking success metric; test the policy in the simulator.

## Evaluate and compare on held-out scenarios

```bash
uv run poe evaluate-bc --model results/models/bc-mate.pt --level all
uv run poe collect --participant mate-heldout --level all --seed-offset 10000
uv run poe analyze --data results/demonstrations --output results/figures/comparison
```

Evaluation defaults to a seed offset of 10000. It records the BC policy through the same
transition writer and also generates a session report. Use the same benchmark and seed offset
for a held-out human baseline. Evaluation refuses training or validation scenarios by default;
`--allow-seen-scenarios` is an explicit diagnostic override and is recorded in session metadata.
Compatible observation/control/success contracts are required. Density and start pose may vary.

BC may struggle with states not covered by human demonstrations or average conflicting
maneuvers. More diverse, high-quality demonstrations are needed to measure real generalization.
The benchmark offers three obstacle densities; it does not automatically implement curriculum
learning. The trainer has no access to images or privileged obstacle geometry beyond the
recorded observations, and it does not guarantee successful parking.

## Synthetic smoke data and sharing

```bash
uv run poe collect --participant smoke --controller random --level easy --max-steps 5
```

`random` and `scripted` run without a window. The scripted controller deliberately holds zero
actions and is intended for deterministic at-goal smoke fixtures, not expert parking. Synthetic
recordings are labeled as such. Training them requires `--allow-synthetic`, which is also stored
in the checkpoint. Automated tests use synthetic data; no human performance results are claimed.

Keep recordings, models and figures under `results/`, whose contents Git ignores. Share those
artifacts through the team's agreed storage separately from code. Preserve the session manifest
and training split metadata alongside plots used in the presentation.
