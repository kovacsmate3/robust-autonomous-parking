# Results

Every run uses the shared pipeline (`poe train`, `poe evaluate`). Evaluation is deterministic
on the 100 fixed `TEST_SEEDS`. Model files and logs are kept under `results/`, which git
ignores, so the numbers are recorded here.

The trained SAC and DDPG models are attached to the
[`models-sac-ddpg` release](https://github.com/kovacsmate3/robust-autonomous-parking/releases/tag/models-sac-ddpg),
the models trained with parked cars and trees (#49) to the
[`models-obstacles` release](https://github.com/kovacsmate3/robust-autonomous-parking/releases/tag/models-obstacles).
Unzip them in the repository root to get `results/models/<run>/`, then `poe evaluate` or
`poe watch` them.

## Baseline PPO (#14)

Unchanged `configs/environment.yaml` and `configs/ppo.yaml` (SB3 default hyperparameters,
`MultiInputPolicy`), 200 000 steps, one environment, commit `629b479`. Each run took about
25 minutes on CPU, with three runs in parallel.

These runs used `collision_reward: -500`, which #15 lowered to -5 (see below). The rerun at
-5 is at the end of this section.

```bash
uv run poe train --algo ppo --seed 0   # and --seed 1, --seed 2
uv run poe evaluate --run results/models/ppo-seed0
```

| Seed | Success | Collision | Timeout | Position error (m) | Heading error (°) | Path length (m) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0% | 0% | 100% | 17.5 | 87.6 | 16.7 |
| 1 | 0% | 24% | 76% | 17.6 | 81.1 | 20.1 |
| 2 | 0% | 2% | 98% | 19.9 | 82.8 | 16.1 |
| **Mean ± std** | **0%** | **8.7 ± 13.3%** | **91.3%** | **18.3 ± 1.4** | **83.8 ± 3.3** | **17.6** |

Errors are measured where each episode ends.

**PPO learns not to crash, but not to park.** In training, the crash rate falls from 100%
to about 10%. Episodes lengthen until they run out at 500 steps, and the return rises from
about -540 to -240. The policy drives about 17 m and stops roughly 18 m from the spot, almost
side-on. Over about 2 000 training episodes there was a single success (seed 2).

- The -500 collision reward makes standing still the safest early strategy. The square-root
  goal term gives little gradient 18 m out, so the policy settles there. This is input for
  the reward variants (#12).
- The success check (#10) cannot be judged from these runs, since no policy succeeds.
- A 50 000-step pilot already showed the same trend: 14% collisions and 0% success on the
  test seeds.

### Rerun with `collision_reward: -5` (#15)

Same `configs/ppo.yaml`, 200 000 steps, commit `f367e70`.

| Seed | Success | Collision | Timeout | Position error (m) | Heading error (°) | Path length (m) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 2% | 98% | 0% | 24.5 | 97.2 | 19.7 |
| 1 | 1% | 99% | 0% | 24.2 | 95.4 | 19.1 |
| 2 | 1% | 99% | 0% | 24.3 | 100.0 | 19.2 |
| **Mean ± std** | **1.3 ± 0.6%** | **98.7 ± 0.6%** | **0%** | **24.4 ± 0.2** | **97.5 ± 2.3** | **19.3** |

**With the cheap crash, PPO learns to crash quickly instead.** From the first 50k steps on,
nearly every training episode ends in a crash after about 15 steps (3 s), and success stays
between 0% and 2%. SAC with SB3's default hyperparameters did the same at -5 (see below), so
PPO's default hyperparameters are the next thing to tune.

## SAC and SAC+HER (#15)

`configs/sac.yaml` (SAC with `HerReplayBuffer`) and `configs/sac_plain.yaml` (the same without
HER), both with the hyperparameters of HighwayEnv's own SAC+HER parking example, 50 000 steps,
`collision_reward: -5`, commit `fcde3f8`. Six runs in parallel took about 4 hours on CPU.

```bash
uv run poe train --algo sac --seed 0 --name sac-her-seed0   # and --seed 1, --seed 2
uv run poe train --algo sac --seed 0 --algo-config configs/sac_plain.yaml --name sac-plain-seed0
uv run poe evaluate --run results/models/sac-her-seed0
```

| Run | Success | Collision | Timeout | Position error (m) | Heading error (°) | Path length (m) |
| --- | --- | --- | --- | --- | --- | --- |
| SAC+HER seed 0 | 95% | 5% | 0% | 2.02 | 8.5 | 26.2 |
| SAC+HER seed 1 | 94% | 6% | 0% | 1.87 | 9.4 | 26.0 |
| SAC+HER seed 2 | 89% | 6% | 5% | 1.90 | 7.2 | 27.6 |
| **SAC+HER mean ± std** | **92.7 ± 3.2%** | **5.7 ± 0.6%** | **1.7%** | **1.93 ± 0.08** | **8.3 ± 1.1** | **26.6** |
| SAC seed 0 | 82% | 16% | 2% | 1.89 | 12.6 | 26.9 |
| SAC seed 1 | 97% | 2% | 1% | 1.82 | 8.9 | 24.7 |
| SAC seed 2 | 95% | 4% | 1% | 1.68 | 9.9 | 26.4 |
| **SAC mean ± std** | **91.3 ± 8.1%** | **7.3 ± 7.6%** | **1.3%** | **1.80 ± 0.11** | **10.5 ± 1.9** | **26.0** |

**Both variants park.** A successful episode takes about 5 s (25 to 30 steps). HER does not
change the final success rate beyond the spread between seeds, but its seeds agree more
closely and it learns faster at first: about 38% training success between 10k and 20k steps,
against 25% without HER. The cars stop about 1.9 m and 8 to 10° from the spot centre, which
the loose success check (#10) still accepts.

### How we got here

The first runs used SB3's default SAC hyperparameters and `collision_reward: -500`, 200 000
steps. SAC+HER and plain SAC both ended at 0% success: like PPO, they learned not to crash and
then timed out about 20 m from the spot. To find out why, SAC+HER was trained for 50 000
steps with one seed, changing one thing at a time:

| Hyperparameters | Collision reward | Success | Collision |
| --- | --- | --- | --- |
| SB3 defaults | -500 (200k steps, 3 seeds) | 0% | 0% |
| SB3 defaults | -5 | 2% | 98% |
| HighwayEnv example | -500 | 0% | 9% |
| HighwayEnv example | -5 | 97% | 2% |

Both changes are needed. With SB3's defaults and -5, the agent drives into a wall within
seconds, because a crash costs less than searching for the spot. With -500, the agent avoids
moving at all. A sweep with the example's hyperparameters gave 97% training success over the
last 10k steps at -5, 21% at -20, 5% at -50 and 0% at -100. These runs were stopped for lack of
memory just before 50k steps, so they have no test-seed evaluation. The team therefore set
`collision_reward` back to -5, the `parking-v0` default.

## DDPG and DDPG+HER (#16)

`configs/ddpg.yaml` (DDPG with `HerReplayBuffer`) and `configs/ddpg_plain.yaml` (the same without
HER). Both use SAC's hyperparameters from `configs/sac.yaml` wherever DDPG has the same setting.
SAC's entropy bonus is replaced by Gaussian action noise with standard deviation 0.1. 50 000
steps, `collision_reward: -5`, commit `4fcf7d6`. Six runs in parallel, two threads each, took
about 2 hours 10 minutes on CPU.

```bash
uv run poe train --algo ddpg --seed 0 --name ddpg-her-seed0   # and --seed 1, --seed 2
uv run poe train --algo ddpg --seed 0 --algo-config configs/ddpg_plain.yaml --name ddpg-plain-seed0
uv run poe evaluate --run results/models/ddpg-her-seed0
```

| Run | Success | Collision | Timeout | Position error (m) | Heading error (°) | Path length (m) |
| --- | --- | --- | --- | --- | --- | --- |
| DDPG+HER seed 0 | 60% | 13% | 27% | 2.38 | 11.5 | 41.4 |
| DDPG+HER seed 1 | 68% | 27% | 5% | 2.86 | 13.2 | 33.9 |
| DDPG+HER seed 2 | 97% | 2% | 1% | 2.41 | 7.2 | 26.3 |
| **DDPG+HER mean ± std** | **75.0 ± 19.5%** | **14.0 ± 12.5%** | **11.0%** | **2.55 ± 0.26** | **10.6 ± 3.1** | **33.9** |
| DDPG seed 0 | 86% | 5% | 9% | 2.08 | 10.7 | 28.6 |
| DDPG seed 1 | 75% | 11% | 14% | 2.30 | 10.5 | 32.4 |
| DDPG seed 2 | 80% | 3% | 17% | 1.93 | 10.9 | 35.3 |
| **DDPG mean ± std** | **80.3 ± 5.5%** | **6.3 ± 4.2%** | **13.3%** | **2.11 ± 0.18** | **10.7 ± 0.2** | **32.1** |

**DDPG parks, but less reliably and more slowly than SAC.** Both variants stay 10 to 15 points
below SAC (92.7% and 91.3%). Unlike SAC, they time out in 11 to 13% of episodes, and episodes
last 80 to 90 steps on average against SAC's 25 to 30. HER makes no clear difference: DDPG+HER
has the best single seed (97%) but also the two worst, so its spread is large.

DDPG learns later than SAC and had not levelled off at 50 000 steps. Training success over the
last 100 episodes was about 10% at 15k steps, about 20% at 22k and 66 to 91% at the end, while
SAC levelled off by about 40k. A longer budget or more action noise may close part of the gap,
but would break the equal-budget comparison with SAC.

## Retraining with parked cars and trees (#49)

`configs/environment_obstacles.yaml`: `environment.yaml` plus 10 parked vehicles, 5 trees and
`observation.proximity` (16 LiDAR cells, 60 m), so the agent can see the obstacles. Same
algorithm configs as the empty-lot runs above, 50 000 steps (PPO 200 000), commit `00bc4a5`.
All 15 runs went through `scripts/train_obstacles.sh --gpu` on an 8-core machine with a GTX 1050
Ti, six at a time; SAC and DDPG trained on the GPU, PPO on the CPU. A SAC or DDPG run took
75 to 115 minutes, a PPO run 3.5 to 4.5 hours.

```bash
JOBS=6 scripts/train_obstacles.sh --gpu   # trains and evaluates all 15 runs
```

| Run | Success | Collision | Timeout | Position error (m) | Heading error (°) | Path length (m) |
| --- | --- | --- | --- | --- | --- | --- |
| SAC+HER seed 0 | 1% | 47% | 52% | 24.76 | 90.0 | 29.2 |
| SAC+HER seed 1 | 50% | 37% | 13% | 7.21 | 33.6 | 20.8 |
| SAC+HER seed 2 | 0% | 71% | 29% | 22.63 | 76.9 | 21.4 |
| **SAC+HER mean ± std** | **17.0 ± 28.6%** | **51.7 ± 17.5%** | **31.3%** | **18.20 ± 9.58** | **66.8 ± 29.5** | **23.8** |
| SAC seed 0 | 9% | 72% | 19% | 13.32 | 57.0 | 19.0 |
| SAC seed 1 | 12% | 75% | 13% | 12.52 | 67.7 | 19.4 |
| SAC seed 2 | 9% | 72% | 19% | 10.85 | 55.4 | 21.5 |
| **SAC mean ± std** | **10.0 ± 1.7%** | **73.0 ± 1.7%** | **17.0%** | **12.23 ± 1.26** | **60.0 ± 6.7** | **20.0** |
| DDPG+HER seed 0 | 27% | 45% | 28% | 5.78 | 23.2 | 31.5 |
| DDPG+HER seed 1 | 36% | 46% | 18% | 6.21 | 23.6 | 31.1 |
| DDPG+HER seed 2 | 19% | 58% | 23% | 8.56 | 32.1 | 30.5 |
| **DDPG+HER mean ± std** | **27.3 ± 8.5%** | **49.7 ± 7.2%** | **23.0%** | **6.85 ± 1.50** | **26.3 ± 5.0** | **31.1** |
| DDPG seed 0 | 9% | 67% | 24% | 11.98 | 47.8 | 25.8 |
| DDPG seed 1 | 10% | 66% | 24% | 11.03 | 55.0 | 31.6 |
| DDPG seed 2 | 4% | 60% | 36% | 11.15 | 51.0 | 27.9 |
| **DDPG mean ± std** | **7.7 ± 3.2%** | **64.3 ± 3.8%** | **28.0%** | **11.39 ± 0.52** | **51.3 ± 3.6** | **28.4** |
| PPO seed 0 | 0% | 100% | 0% | 23.54 | 85.0 | 12.8 |
| PPO seed 1 | 0% | 100% | 0% | 23.84 | 85.2 | 13.1 |
| PPO seed 2 | 1% | 99% | 0% | 23.47 | 82.8 | 13.2 |
| **PPO mean ± std** | **0.3 ± 0.6%** | **99.7 ± 0.6%** | **0.0%** | **23.62 ± 0.20** | **84.3 ± 1.3** | **13.0** |

**At 50 000 steps, retraining with obstacles is worse than not retraining.** The empty-lot
models from the sections above, evaluated on the same scene and the same 100 test seeds, park
far more often, although they cannot see the obstacles (no `proximity` in their observation):

```bash
uv run poe evaluate --run results/models/sac-her-seed0 --set vehicles_count=10 --set trees_count=5 \
  --output results/models/sac-her-seed0/evaluation-obstacles
```

| Algorithm (mean ± std of 3 seeds) | Empty lot | Empty-lot model, obstacles | Retrained, obstacles | Collision, empty-lot model / retrained |
| --- | --- | --- | --- | --- |
| SAC+HER | 92.7 ± 3.2% | 65.3 ± 3.2% | 17.0 ± 28.6% | 34.0% / 51.7% |
| SAC | 91.3 ± 8.1% | 67.0 ± 6.2% | 10.0 ± 1.7% | 32.3% / 73.0% |
| DDPG+HER | 75.0 ± 19.5% | 49.3 ± 15.9% | 27.3 ± 8.5% | 46.0% / 49.7% |
| DDPG | 80.3 ± 5.5% | 61.0 ± 0.0% | 7.7 ± 3.2% | 33.3% / 64.3% |
| PPO | 1.3 ± 0.6% | 1.3 ± 0.6% | 0.3 ± 0.6% | 98.7% / 99.7% |

The obstacles cost the empty-lot models 19 to 27 points of success, almost all of it to
collisions; timeouts fall to 1 to 6%. The retrained models crash at least as often and park
far less.

**The off-policy runs had not finished learning.** Training success over the last 100 episodes,
averaged per 10k steps:

| Run | 0–10k | 10–20k | 20–30k | 30–40k | 40–50k |
| --- | --- | --- | --- | --- | --- |
| DDPG+HER (3 seeds) | 0.01 | 0.02 | 0.10 | 0.22 | 0.27 |
| SAC+HER (3 seeds) | 0.01 | 0.04 | 0.11 | 0.26 | 0.24 |
| SAC | 0.01 | 0.02 | 0.04 | 0.07 | 0.10 |
| DDPG | 0.01 | 0.03 | 0.03 | 0.06 | 0.10 |
| PPO (200k steps, 40k per column) | 0.01 | 0.01 | 0.01 | 0.02 | 0.02 |

HER more than doubles training success for both SAC and DDPG, and only takes off after 20 to
30k steps. SAC+HER swings between blocks per seed (0.32 then 0.21 for seed 0), which is why its
test results range from 0% to 50%. PPO does not learn in 200 000 steps, as in the empty lot
(SB3's default hyperparameters; see [Tuned PPO (#48)](#tuned-ppo-48) for PPO that parks).
The next step is a longer budget for SAC+HER and DDPG+HER:

```bash
ONLY="sac-her ddpg-her" TIMESTEPS=150000 SUFFIX=-150k JOBS=6 scripts/train_obstacles.sh --gpu
```

### 150 000 steps for SAC+HER and DDPG+HER

Same setup, 150 000 steps, commit `bb639ff`. Six runs in parallel on the same machine took
5.2 hours (DDPG+HER) and 5.7 hours (SAC+HER). The first 50 000 steps reproduce the 50k runs
exactly.

| Run | Success | Collision | Timeout | Position error (m) | Heading error (°) | Path length (m) |
| --- | --- | --- | --- | --- | --- | --- |
| SAC+HER seed 0 | 0% | 60% | 40% | 25.47 | 65.5 | 22.8 |
| SAC+HER seed 1 | 74% | 24% | 2% | 5.30 | 23.6 | 20.7 |
| SAC+HER seed 2 | 70% | 24% | 6% | 5.77 | 22.7 | 21.1 |
| **SAC+HER mean ± std** | **48.0 ± 41.6%** | **36.0 ± 20.8%** | **16.0%** | **12.18 ± 11.51** | **37.3 ± 24.5** | **21.5** |
| DDPG+HER seed 0 | 65% | 31% | 4% | 6.15 | 25.3 | 21.6 |
| DDPG+HER seed 1 | 72% | 24% | 4% | 5.31 | 20.7 | 24.4 |
| DDPG+HER seed 2 | 66% | 29% | 5% | 5.82 | 21.7 | 24.7 |
| **DDPG+HER mean ± std** | **67.7 ± 3.8%** | **28.0 ± 3.6%** | **4.3%** | **5.76 ± 0.42** | **22.6 ± 2.5** | **23.6** |

Training success, averaged per 10k steps:

| Run | 10k | 30k | 50k | 70k | 90k | 110k | 130k | 150k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DDPG+HER seed 0 | 0.01 | 0.07 | 0.24 | 0.59 | 0.61 | 0.69 | 0.72 | 0.75 |
| DDPG+HER seed 1 | 0.00 | 0.04 | 0.28 | 0.43 | 0.55 | 0.72 | 0.68 | 0.76 |
| DDPG+HER seed 2 | 0.01 | 0.19 | 0.30 | 0.46 | 0.61 | 0.73 | 0.77 | 0.75 |
| SAC+HER seed 0 | 0.01 | 0.15 | 0.21 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 |
| SAC+HER seed 1 | 0.01 | 0.09 | 0.38 | 0.65 | 0.76 | 0.77 | 0.79 | 0.81 |
| SAC+HER seed 2 | 0.01 | 0.09 | 0.14 | 0.09 | 0.49 | 0.65 | 0.73 | 0.74 |

**With 150 000 steps, retraining beats the empty-lot models on the obstacle scene.** DDPG+HER
parks in 67.7% of episodes against 49.3% for the empty-lot DDPG+HER, with fewer collisions
(28% against 46%), and its three seeds agree. Two SAC+HER seeds reach 70 to 74%, against
65.3% for the empty-lot SAC+HER.

**SAC+HER is unstable here.** Seeds 0 and 2 both collapsed to almost no successes after about
40k steps. Seed 2 recovered from 80k on; seed 0 never did and ends in collisions and timeouts.
The learning rate (1e-3) and `tau` (0.05) from HighwayEnv's example are the first suspects (#52).
DDPG+HER, with the same values, did not collapse. Training levels off at about 75 to 80%, so
more steps would add little.

### Diagnosis: the agents crash on purpose

The SAC and DDPG models above drive into trees although the LiDAR sees them: blanking the
LiDAR changes their actions a lot, but the reward makes a crash cheap. Every step costs about
-0.1 to -0.9 and a crash ends the episode, so -5 for a crash costs barely more than parking and
far less than a timeout. Mean evaluation return per outcome, seed 0:

| Run | Success | Collision | Timeout |
| --- | --- | --- | --- |
| DDPG+HER 150k | -7.1 (22 steps) | -10.5 (12 steps) | -68 |
| SAC (no HER) 50k | -12.1 (57 steps) | -13.3 (20 steps) | -107 |
| SAC+HER 150k | none | -19.2 (30 steps) | -221 |

The LiDAR was also hard to use: rays in the world frame, measured from the car's centre and
divided by 60 m, so everything within 8 m fell in 0 to 0.13. The changes below are tried one at
a time, all at 50 000 steps (PPO 200 000), three seeds, 100 test seeds each.

### Ego-frame LiDAR, 20 m (`-ego`)

`observation.proximity: {cells: 16, maximum_range: 20, ego_frame: true}`: rays turn with the
car and measure from its outline (see `docs/environment.md`). Commit `d4be47c`, about 5.75 h
for all 15 runs on the GTX 1050 Ti machine, four at a time.

```bash
SUFFIX=-ego scripts/train_obstacles.sh --gpu
```

| Algorithm | Success per seed | Success mean ± std | Collision | Timeout |
| --- | --- | --- | --- | --- |
| SAC+HER | 51%, 30%, 62% | 47.7% ± 16.3% | 35% | 17% |
| SAC | 19%, 0%, 19% | 12.7% ± 11.0% | 69% | 19% |
| DDPG+HER | 60%, 25%, 0% | 28.3% ± 30.1% | 49% | 23% |
| DDPG | 5%, 4%, 1% | 3.3% ± 2.1% | 68% | 28% |
| PPO | 0%, 0%, 0% | 0.0% ± 0.0% | 100% | 0% |

Only SAC+HER clearly gains (17.0% to 47.7% against the 60 m world-frame LiDAR at the same
budget). DDPG+HER seed 2 circles (704 m path per episode).

### Ego LiDAR plus a trees curriculum (`-ego-cur`)

`configs/curriculum.yaml`: 0 trees for the first 30% of training, 2 until 60%, then the full
scene. Evaluation always uses the full scene. Commit `d4be47c`, about 5.6 h.

```bash
CURRICULUM=configs/curriculum.yaml SUFFIX=-ego-cur scripts/train_obstacles.sh --gpu
```

| Algorithm | Success per seed | Success mean ± std | Collision | Timeout |
| --- | --- | --- | --- | --- |
| SAC+HER | 2%, 75%, 53% | 43.3% ± 37.4% | 38% | 19% |
| SAC | 49%, 26%, 40% | 38.3% ± 11.6% | 51% | 10% |
| DDPG+HER | 60%, 0%, 0% | 20.0% ± 34.6% | 58% | 22% |
| DDPG | 31%, 10%, 24% | 21.7% ± 10.7% | 50% | 28% |
| PPO | 0%, 0%, 0% | 0.0% ± 0.0% | 100% | 0% |

The curriculum helps the algorithms without HER on every seed (SAC 12.7% to 38.3%, DDPG 3.3%
to 21.7%). With HER the seed spread is larger than any difference.

### Stricter, rewarded success (`-ego-cur-strict`, partial)

Watching these models showed many "successes" that were not parked: up to 4.6 m from the spot
centre, and at 11 to 14 km/h (median, seed 0; up to 29 km/h), since success ignored speed and
the episode ended before the car hit anything. Cars that backed in were rejected, and many
timeouts stopped on the line next to the right spot, at a goal term just below the threshold,
because reaching it earned nothing extra. The scene of these runs requires 1 m, 10 degrees and
0.5 m/s, accepts either heading (`reverse_parking`), adds `success_reward: 2` and weights
`vx`/`vy` 0.02 in the reward. Commit `b6cf776`, with the curriculum. It is now
`configs/environment_obstacles_strict.yaml`, which keeps `success_reward: 0` (see the reward
variants of #12); `--set success_reward=2` reproduces these runs. `environment_obstacles.yaml`
is unchanged, so the results above still reproduce.

```bash
CURRICULUM=configs/curriculum.yaml SUFFIX=-ego-cur-strict scripts/train_obstacles.sh --gpu
```

**Partial: seeds 0 and 1 only; seed 2 is still training.**

| Algorithm | Success per seed | Success mean ± std | Collision | Timeout |
| --- | --- | --- | --- | --- |
| SAC+HER | 23%, 17% | 20.0% ± 4.2% | 41% | 39% |
| SAC | 0%, 1% | 0.5% ± 0.7% | 83% | 16% |
| DDPG+HER | 5%, 5% | 5.0% ± 0.0% | 57% | 38% |
| DDPG | 9%, 0% | 4.5% ± 6.4% | 64% | 32% |
| PPO | 0%, 0% | 0.0% ± 0.0% | 100% | 0% |

The `-ego-cur` models, trained on the old reward but judged by the new success
(`poe evaluate --set` with the four keys above), do as well or better on the same seeds:

| Algorithm | Success per seed | Success mean ± std | Collision | Timeout |
| --- | --- | --- | --- | --- |
| SAC+HER | 0%, 40% | 20.0% ± 28.3% | 48% | 32% |
| SAC | 14%, 8% | 11.0% ± 4.2% | 64% | 24% |
| DDPG+HER | 30%, 0% | 15.0% ± 21.2% | 58% | 27% |
| DDPG | 12%, 6% | 9.0% ± 4.2% | 53% | 38% |

So far training on the new reward does not help, and SAC without HER crashes more. The
timeouts show why: in 10 timeouts of SAC+HER seed 0 (40 test seeds) the car has stopped
(median speed 0) and is straight and roughly centred (median 0.9 m across the spot), but
1.6 m short of the spot centre along it. `reward_weights` gives that direction 0.3 against 1
across, so stopping short costs almost nothing (goal term about -0.13) while the 1 m tolerance
rejects it. A proposed next step is to weight both directions equally (`reward_weights:
[1, 1, 0.02, 0.02, 0.02, 0.02]`) and raise `success_reward` to 5.

## Tuned PPO (#48)

`configs/ppo.yaml` with the hyperparameters of a known-good SB3 PPO parking setup
([MKatrodiya/Automatic-Parking](https://github.com/MKatrodiya/Automatic-Parking)): learning rate
1e-3, rollouts of 1920 steps in each of 8 parallel environments (`n_envs`), batch size 64,
5 epochs, `gamma` 0.95, `ent_coef` 0.005. Unchanged `configs/environment.yaml`
(`collision_reward: -5`), 3 000 000 steps, commit `dfc112c` with `--timesteps 3000000`, which is
now the default in `configs/ppo.yaml`. Two runs in parallel on a 20-thread laptop CPU took 2 to
2.75 hours each.

```bash
uv run poe train --algo ppo --seed 0   # and --seed 1, --seed 2
uv run poe evaluate --run results/models/ppo-seed0
```

| Run | Success | Collision | Timeout | Position error (m) | Heading error (°) | Path length (m) |
| --- | --- | --- | --- | --- | --- | --- |
| PPO seed 0 | 99% | 1% | 0% | 1.72 | 5.8 | 28.2 |
| PPO seed 1 | 95% | 5% | 0% | 1.78 | 10.8 | 27.2 |
| PPO seed 2 | 95% | 5% | 0% | 1.81 | 11.6 | 27.1 |
| **PPO mean ± std** | **96.3 ± 2.3%** | **3.7 ± 2.3%** | **0.0%** | **1.77 ± 0.04** | **9.4 ± 3.1** | **27.5** |

**By HighwayEnv's success check, tuned PPO parks as reliably as SAC, and faster.** 96.3% is
within the spread between seeds of SAC+HER (92.7 ± 3.2%). A successful episode takes about 18
steps (3.7 s), against SAC's 25 to 30, and ends about 1.8 m and 9° from the spot centre, like
SAC's. But it ends without stopping: with a strict success check that requires a stop, PPO
parks in none of the test episodes (see below).

**But PPO uses 60 times more environment steps than SAC and DDPG** (3 000 000 against 50 000),
so this is not the equal-budget comparison that SAC and DDPG have. PPO is on-policy: it uses
each step for 5 epochs and discards it, while SAC and DDPG replay every step from their buffers.
In its first 200 000 steps PPO's training success is about 1%. Measured in wall-clock time the
budgets are closer: 2 to 2.75 hours per PPO run here, two at a time, against about 2 to 4 hours
for the SAC and DDPG runs above, six at a time on another machine.

**2 000 000 steps were not enough.** Three separate runs with the same hyperparameters and
2 000 000 steps (seed 0 at commit `4167237`, seeds 1 and 2 at `dfc112c`) parked in 94%, 67% and
74% of test episodes (78.3 ± 14.0%), with 21.7% collisions, 2.72 m and 22.6° error. Training
success of the 3M runs was still rising at the end:

| Steps | 0–0.5M | 0.5–1M | 1–1.5M | 1.5–2M | 2–2.5M | 2.5–3M |
| --- | --- | --- | --- | --- | --- | --- |
| Training success (mean of 3 seeds) | 0.07 | 0.44 | 0.63 | 0.72 | 0.80 | 0.87 |

On the obstacle scene of #49 (`--set vehicles_count=10 --set trees_count=5`), without seeing
the obstacles, these empty-lot models park in 66.3 ± 1.5% of episodes (33.7% collisions), like
the empty-lot SAC+HER (65.3 ± 3.2%).

### Strict success: the tuned PPO does not stop in the spot

HighwayEnv's success check ignores speed, and the episode ends at the first step the goal term
rises above -0.12. At that step the tuned PPO is driving at a median 8.9 to 10.1 m/s per seed
(SAC+HER: 4.4 to 5.7 m/s), and none of its successful episodes has stopped (details in #54).
With the opt-in strict check of #10, an episode only ends as a success once the car is also
within 1 m and 10° of the spot centre and at most 0.5 m/s:

```bash
uv run poe evaluate --run results/models/ppo-seed0 --set success_position_tolerance=1.0 \
  --set success_heading_tolerance_degrees=10 --set success_speed_tolerance=0.5 \
  --output results/models/ppo-seed0/evaluation-strict
```

| Model (mean ± std of 3 seeds) | Success, HighwayEnv | Success, strict | Collision, strict | Timeout, strict |
| --- | --- | --- | --- | --- |
| PPO tuned, 3M steps | 96.3 ± 2.3% (99 / 95 / 95) | **0%** (0 / 0 / 0) | 99.7% | 0.3% |
| SAC+HER, 50k steps | 89.3 ± 6.4% (82 / 92 / 94) | **53.3 ± 28.0%** (21 / 68 / 71) | 38.0% | 8.7% |

The SAC+HER models here are local retrains with the same config and code (commit `8e60bf5`), not
the release models of the SAC section, which park in 92.7% by HighwayEnv's check.

Without the early end, PPO keeps driving at about 10 m/s and hits the wall behind the spot.
SAC+HER often turns back and settles in the spot. **So the tuned PPO matches SAC+HER only by
HighwayEnv's loose check; at parking and stopping, SAC+HER is far ahead.** #54 proposes the
strict check as the headline metric and a reward that gives the car a reason to stop.

### Side note: tuned PPO retrained on the obstacle scene, 2M steps

Before the budget was settled, the tuned PPO was also trained on
`configs/environment_obstacles.yaml` for 2 000 000 steps, commit `dfc112c`, two runs at a time
on the same laptop, 4.3 to 4.7 hours each. They are below the 3M budget, so they are not a final
result for #49.

| Run | Success | Collision | Timeout | Position error (m) | Heading error (°) | Path length (m) |
| --- | --- | --- | --- | --- | --- | --- |
| PPO seed 0 | 49% | 51% | 0% | 7.50 | 34.4 | 21.0 |
| PPO seed 1 | 60% | 40% | 0% | 7.78 | 34.7 | 21.2 |
| PPO seed 2 | 60% | 40% | 0% | 6.70 | 36.8 | 20.9 |
| **PPO mean ± std** | **56.3 ± 6.4%** | **43.7 ± 6.4%** | **0.0%** | **7.33 ± 0.56** | **35.3 ± 1.3** | **21.0** |

Unlike PPO with the default hyperparameters (0.3%), it parks, but no better than not
retraining: the empty-lot PPO models park on the same scene in 57.7% (2M) and 66.3% (3M) of
episodes, and DDPG+HER retrained for 150 000 steps in 67.7%. Training success rose by only
2 points over the last 400k steps (0.48 to 0.50), so more steps alone would probably add little.

## Sensor-noise robustness (#19)

The empty-lot models, evaluated with Gaussian noise on what the policy sees (`observation_noise`,
see "Sensor noise" in `docs/environment.md`), without retraining. The noise level is the
standard deviation as a fraction of each feature's scale: 0.01 means 1 m on `x` and `y`,
0.05 m/s on `vx` and `vy` and about 0.6° of heading. The goal stays exact, and success,
collisions and errors are measured on the true state. Every level plays the same 100
`TEST_SEEDS`, so only the noise differs. SAC+HER, SAC, DDPG+HER and DDPG are the models of #15
and #16 from the release; PPO is the tuned PPO of #48 (3 000 000 steps, commit `dfc112c`, PR
[#53](https://github.com/adorjannm/EIENAP9-project/pull/53)). Commit `2652587`; the 75
evaluations took about 28 minutes on the laptop, two at a time.

```bash
uv run poe evaluate --run results/models/sac-her-seed0 --set observation_noise=0.02 \
  --output results/models/sac-her-seed0/evaluation-noise-0.02
```

Level 0 (`--set observation_noise=0`) reproduces every success, collision and timeout count of
the sections above. All tables give the mean ± std of 3 seeds; the column headers give the
position noise.

Success:

| Algorithm | 0 | 0.01 (1 m) | 0.02 (2 m) | 0.05 (5 m) | 0.1 (10 m) |
| --- | --- | --- | --- | --- | --- |
| SAC+HER | 92.7 ± 3.2% | 94.0 ± 2.6% | 80.3 ± 5.5% | 29.7 ± 1.5% | 10.7 ± 3.2% |
| SAC | 91.3 ± 8.1% | 89.3 ± 4.6% | 73.3 ± 7.8% | 28.0 ± 1.0% | 6.3 ± 1.5% |
| DDPG+HER | 75.0 ± 19.5% | 79.3 ± 14.7% | 64.3 ± 15.3% | 22.3 ± 7.1% | 7.0 ± 1.0% |
| DDPG | 80.3 ± 5.5% | 80.0 ± 7.2% | 73.3 ± 13.3% | 32.3 ± 14.2% | 14.7 ± 5.1% |
| PPO (#48) | 96.3 ± 2.3% | 85.7 ± 5.0% | 54.7 ± 3.1% | 17.0 ± 2.0% | 8.0 ± 2.0% |

Collision:

| Algorithm | 0 | 0.01 (1 m) | 0.02 (2 m) | 0.05 (5 m) | 0.1 (10 m) |
| --- | --- | --- | --- | --- | --- |
| SAC+HER | 5.7 ± 0.6% | 5.7 ± 2.1% | 17.7 ± 2.9% | 70.3 ± 1.5% | 89.3 ± 3.2% |
| SAC | 7.3 ± 7.6% | 10.0 ± 4.4% | 25.3 ± 7.0% | 71.3 ± 1.5% | 93.7 ± 1.5% |
| DDPG+HER | 14.0 ± 12.5% | 19.0 ± 14.1% | 33.3 ± 13.9% | 76.7 ± 7.0% | 93.0 ± 1.0% |
| DDPG | 6.3 ± 4.2% | 12.7 ± 5.9% | 21.0 ± 6.9% | 63.3 ± 12.7% | 84.3 ± 5.8% |
| PPO (#48) | 3.7 ± 2.3% | 14.3 ± 5.0% | 45.3 ± 3.1% | 83.0 ± 2.0% | 92.0 ± 2.0% |

The rest are timeouts: at most 7.3% at any level above 0, and none for PPO.

Final position error (m):

| Algorithm | 0 | 0.01 (1 m) | 0.02 (2 m) | 0.05 (5 m) | 0.1 (10 m) |
| --- | --- | --- | --- | --- | --- |
| SAC+HER | 1.93 ± 0.08 | 1.75 ± 0.11 | 2.03 ± 0.13 | 4.12 ± 0.17 | 6.59 ± 0.42 |
| SAC | 1.80 ± 0.11 | 1.75 ± 0.03 | 2.23 ± 0.37 | 4.60 ± 0.57 | 7.47 ± 1.45 |
| DDPG+HER | 2.55 ± 0.25 | 2.25 ± 0.40 | 2.57 ± 0.56 | 5.07 ± 1.08 | 7.99 ± 0.57 |
| DDPG | 2.10 ± 0.19 | 2.20 ± 0.30 | 2.36 ± 0.33 | 4.27 ± 0.89 | 7.17 ± 0.60 |
| PPO (#48) | 1.77 ± 0.04 | 1.78 ± 0.09 | 2.63 ± 0.14 | 4.45 ± 0.16 | 9.08 ± 0.79 |

Final heading error (°):

| Algorithm | 0 | 0.01 (1 m) | 0.02 (2 m) | 0.05 (5 m) | 0.1 (10 m) |
| --- | --- | --- | --- | --- | --- |
| SAC+HER | 8.3 ± 1.1 | 8.7 ± 0.3 | 8.7 ± 1.1 | 16.9 ± 1.7 | 27.4 ± 4.9 |
| SAC | 10.5 ± 1.9 | 10.6 ± 2.3 | 10.9 ± 2.2 | 19.4 ± 3.2 | 29.8 ± 10.1 |
| DDPG+HER | 10.7 ± 3.2 | 10.1 ± 4.0 | 11.7 ± 4.9 | 22.3 ± 3.7 | 32.9 ± 2.4 |
| DDPG | 10.5 ± 0.1 | 11.2 ± 1.9 | 12.8 ± 1.9 | 18.2 ± 3.0 | 29.3 ± 1.7 |
| PPO (#48) | 9.4 ± 3.1 | 10.5 ± 2.9 | 12.5 ± 1.7 | 20.5 ± 2.7 | 37.1 ± 4.9 |

**Up to 1 m of position noise costs SAC and DDPG nothing, but tuned PPO 10 points.** At 0.01
the four off-policy variants stay within their spread between seeds, while PPO falls from the
best success rate (96.3%) to 85.7%. At 0.02 PPO is the worst (54.7%) and SAC+HER the best
(80.3%).

**From 2 m on, every algorithm degrades, and it fails by crashing.** At 0.05 success is 17 to
32%, at 0.1 it is 6 to 15%. No algorithm is clearly more robust there: DDPG's lead at 0.05
(32.3 ± 14.2%) is within its spread. The crashed episodes end a median of 4.0 to 4.8 m from
the spot centre (SAC+HER, DDPG and PPO at 0.02 and 0.05), after 22 to 29 steps, about as long
as a clean park takes. That places them at the wall 7 m behind the spot centre, the only
obstacle that close in the empty lot: the cars reach their spot, miss the success tolerance
and drive on into the wall.

**A little noise un-sticks DDPG.** Its timeouts fall with noise: DDPG+HER seed 0 times out in
27% of the noise-free episodes and in 5% at 0.01, and parks in 74% instead of 60%. Those
timeouts were stalls that a small disturbance breaks.

**HER makes no clear difference.** SAC+HER is 2 to 7 points ahead of SAC at every level above 0,
and DDPG+HER 8 to 10 points behind DDPG from 0.02 on. So HER helps SAC slightly and hurts DDPG
slightly, but with 3 seeds neither gap is clearly larger than the spread between seeds.

1 m of position noise is the most these policies tolerate, and PPO already suffers at 1 m. That
is two thirds of the 1.44 m success tolerance across the spot. Training with noise (the optional part of #19) and
noise on the LiDAR of the obstacle models are not done yet.

## Reward variants for SAC+HER (#12)

SAC+HER with `configs/sac.yaml`, 50 000 steps, three seeds per variant, commit `cee71b1`. Each
variant changes one key of `configs/environment.yaml` (see `docs/environment.md`):

- **Success bonus:** `reward_success_bonus: 5`, added once the goal term is above -0.12.
- **Heading weight:** `reward_heading_weight: 0.1` on `cos_h` and `sin_h` instead of 0.02.

Every run judges success on the unchanged goal term, so the rates compare directly. The
baseline is SAC+HER with the unchanged reward: the three #15 models above, plus the same seeds
trained again with the same training code at commit `8e60bf5` (82%, 92% and 94%). Retraining a
seed does not reproduce its model, so these six runs show how far runs spread with no change at
all. The variants trained on a laptop CPU, two at a time, in about 2 hours each.

```bash
uv run poe train --algo sac --seed 0 --name sac-her-success-bonus-seed0 --set reward_success_bonus=5
uv run poe train --algo sac --seed 0 --name sac-her-heading-seed0 --set reward_heading_weight=0.1
uv run poe evaluate --run results/models/sac-her-heading-seed0
```

| Run | Success | Collision | Timeout | Position error (m) | Heading error (°) | Path length (m) | Episode length (steps) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Baseline mean ± std (6 runs)** | **91.0 ± 4.9%** | **7.7 ± 4.1%** | **1.3%** | **1.93 ± 0.06** | **8.3 ± 0.8** | **26.5** | **31** |
| Success bonus seed 0 | 76% | 16% | 8% | 3.36 | 10.3 | 30.5 | 68 |
| Success bonus seed 1 | 64% | 11% | 25% | 5.19 | 19.2 | 27.2 | 152 |
| Success bonus seed 2 | 69% | 7% | 24% | 4.01 | 9.7 | 37.7 | 150 |
| **Success bonus mean ± std** | **69.7 ± 6.0%** | **11.3 ± 4.5%** | **19.0%** | **4.19 ± 0.93** | **13.1 ± 5.3** | **31.8** | **124** |
| Heading weight seed 0 | 84% | 16% | 0% | 2.36 | 9.3 | 26.1 | 20 |
| Heading weight seed 1 | 95% | 3% | 2% | 2.10 | 6.2 | 27.7 | 31 |
| Heading weight seed 2 | 84% | 13% | 3% | 3.70 | 9.8 | 26.0 | 38 |
| **Heading weight mean ± std** | **87.7 ± 6.4%** | **10.7 ± 6.8%** | **1.7%** | **2.72 ± 0.86** | **8.4 ± 1.9** | **26.6** | **30** |

Every model was also evaluated on six scenes it did not train on, for example:

```bash
uv run poe evaluate --run results/models/sac-her-heading-seed0 --set random_start=true \
  --output results/models/sac-her-heading-seed0/evaluation-random_start=True
```

Success rate (mean ± std over the runs), with the collision rate in brackets:

| Scene | Baseline (6 runs) | Success bonus | Heading weight |
| --- | --- | --- | --- |
| Empty lot (training scene) | 91.0 ± 4.9% (8%) | 69.7 ± 6.0% (11%) | 87.7 ± 6.4% (11%) |
| 5 parked cars | 87.0 ± 6.2% (12%) | 64.7 ± 4.7% (19%) | 86.0 ± 6.9% (13%) |
| 10 parked cars | 83.2 ± 6.9% (16%) | 63.0 ± 5.0% (22%) | 83.7 ± 6.4% (15%) |
| 5 trees | 78.8 ± 4.4% (20%) | 57.7 ± 6.4% (28%) | 74.3 ± 6.7% (25%) |
| 10 parked cars, 5 trees | 62.8 ± 6.6% (37%) | 51.3 ± 4.2% (39%) | 64.7 ± 3.1% (34%) |
| Random start | 71.5 ± 4.9% (21%) | 44.0 ± 2.6% (33%) | 57.3 ± 6.8% (38%) |
| Random start, 10 parked cars | 57.8 ± 7.1% (39%) | 35.3 ± 2.1% (48%) | 55.7 ± 2.3% (42%) |
| **Mean of the 6 held-out scenes** | **73.5 ± 4.7% (24%)** | **52.7 ± 2.9% (31%)** | **70.3 ± 3.4% (28%)** |

Share of training episodes that succeeded, per 10k steps:

| Runs | 0–10k | 10–20k | 20–30k | 30–40k | 40–50k | Crashes, 40–50k | Episode length, 40–50k (steps) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (6) | 0.05 | 0.37 | 0.70 | 0.89 | 0.95 | 0.04 | 29 |
| Success bonus (3) | 0.00 | 0.12 | 0.32 | 0.64 | 0.78 | 0.11 | 98 |
| Heading weight (3) | 0.02 | 0.17 | 0.43 | 0.69 | 0.82 | 0.18 | 26 |

**Neither variant beats the unchanged reward, so the defaults stay: no bonus, heading weight
0.02.**

**The success bonus makes SAC+HER worse in every scene.** It parks in 69.7% of the training
scenes against 91.0%, and in 52.7% of the held-out scenes against 73.5%, and it learns more
slowly. The difference is mostly timeouts: 57 of the 300 test episodes run the full 100 s, and
half of those end within 3.8 m of the spot. When it does park, it parks straighter (5.0°
against 7.9°) but further from the centre (2.24 m against 1.74 m). A likely cause is HER
rather than the bonus itself. SB3's `HerReplayBuffer` keeps the stored `done` flag when it
relabels a goal, so a relabelled transition that ends at its goal earns +5 without ending the
episode. The critic thus sees +5 paid at every step for standing at a goal, while the real goal
pays it once. This is untested; training plain SAC (`configs/sac_plain.yaml`) with the bonus
would tell.

**The heading weight changes little, and nothing for the better.** On the training scene and on
the held-out mean it stays within the spread of the baseline runs (87.7% against 91.0%, 70.3%
against 73.5%). Successful parks are no straighter: 8.4° against 7.9°. From a random start it
parks less often, 57.3% against 71.5%, and all three seeds score below all six baseline runs.
It also learns more slowly and still crashes in 18% of training episodes at the end, against
4%.

## Final runs: obstacles and sensor noise in training (#30)

SAC+HER and DDPG+HER trained on `configs/environment_obstacles_strict.yaml` (10 parked cars, 5
trees, 20 m ego-frame LiDAR, strict success, reverse parking accepted) for 150 000 steps, and
SAC+HER trained on `configs/environment_strict.yaml` with Gaussian position noise
(`observation_noise` 0.005, 0.01, 0.02 = 0.5, 1, 2 m), three seeds each. Commit `0364528` (the
`-dirty` in `run.yaml` is an untracked `.claude/` folder only), one machine (Windows host, AMD RX
6700 XT, ROCm PyTorch), three or four runs at a time; an obstacle run took about 2.5 to 3 hours, a 100k
noise run about 1.3 hours. Models, run files, monitor CSVs and every evaluation are in the
[`models-final` release](https://github.com/kovacsmate3/robust-autonomous-parking/releases/tag/models-final).

```bash
uv run poe train --algo sac --seed 0 --env-config configs/environment_obstacles_strict.yaml \
  --timesteps 150000 --checkpoint-every 10000 --name sac-her-obstacles-strict-150k-seed0
uv run poe train --algo sac --seed 0 --env-config configs/environment_strict.yaml \
  --set observation_noise=0.005 --timesteps 100000 --name sac-her-strict-noise005-100k-seed0
uv run poe evaluate --run results/models/sac-her-obstacles-strict-150k-seed0 --termination stable
```

Stable success (strict pose held for 1 s) on each model's training scene, per seed:

| Family | Seed 0 | Seed 1 | Seed 2 | Mean | Collision |
| --- | --- | --- | --- | --- | --- |
| SAC+HER, obstacles, 150k | 78% | 28% | 68% | **58.0%** | 29.3% |
| DDPG+HER, obstacles, 150k | 53% | 30% | 0% | 27.7% | 45.0% |
| SAC+HER, strict scene, no noise (`models-sac-strict`) | 76% | 68% | 75% | **73.0%** | 4.3% |
| SAC+HER, strict scene, 0.5 m noise, 100k | 12% | 32% | 13% | 19.0% | 26.3% |
| SAC+HER, strict scene, 1 m noise, 100k | 6% | 3% | 3% | 4.0% | 56.0% |
| SAC+HER, strict scene, 2 m noise, 50k | 0% | 1% | 1% | 0.7% | 78.0% |

**Obstacle retraining gives the best single model but not a better family.** SAC+HER seed 0
parks stably in 78% of obstacle episodes and in 85% of empty-lot episodes, the best results of
the project. Over three seeds, though, SAC+HER retrained on obstacles (58.0%) only matches the
empty-lot strict SAC+HER placed among the same 10 cars and 5 trees without LiDAR (55.3%, below):
the spread between seeds (up to 53 points) dominates. SAC+HER beats DDPG+HER here as everywhere
with the strict check.

**Noise in training prevents learning.** Training success, averaged over seeds, never passes 22% at
any noise level, against 65% without noise at 50k steps; the 1 and 2 m runs crash in 52 to 74% of episodes even
when evaluated without noise, the 0.5 m runs mostly time out. The robust policy is the one trained
without noise (77% stable at 1 m and 53% at 2 m of evaluation noise).

### Unseen scenes and sensor noise for the strict-scene families

Every strict-scene family of the `models-sac-strict`, `models-ddpg-strict` and
`models-ppo-strict` releases, evaluated with `--termination stable` on the six held-out scenes
and three noise levels (folders `evaluation-stable-<KEY>=<VALUE>/`, also in the `models-final`
release), together with the new runs. Stable success, mean of 3 seeds; the noise columns are
measured on each model's training scene:

| Trained on | Training scene | 5 cars | 10 cars | 5 trees | 10 cars + 5 trees | Random start | Random start + 10 cars | Noise 1 m | Noise 2 m | Noise 5 m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SAC+HER, strict scene | 73.0 | 70.3 | 68.0 | 64.7 | 55.3 | 39.3 | 39.3 | 76.7 | 53.0 | 2.7 |
| SAC, strict scene | 17.7 | 17.3 | 17.3 | 17.0 | 14.3 | 6.0 | 6.0 | 24.0 | 20.0 | 2.3 |
| DDPG+HER, strict scene | 15.0 | 14.7 | 14.3 | 14.3 | 12.7 | 9.0 | 10.7 | 23.3 | 17.0 | 1.0 |
| DDPG, strict scene | 5.7 | 5.7 | 5.7 | 5.3 | 4.7 | 0.7 | 0.3 | 11.7 | 13.0 | 2.0 |
| PPO, strict scene, 3M | 6.0 | 6.0 | 6.0 | 5.3 | 5.7 | 2.7 | 3.3 | 5.7 | 11.3 | 3.0 |
| SAC+HER, random starts¹ | 48.0 | 43.7 | 36.7 | 39.7 | 34.0 | — | — | 36.7 | 7.3 | 0.0 |
| SAC+HER, obstacles, 150k² | 58.0 | 62.7 | — | — | 58.0 | 36.0 | — | 58.0 | 44.3 | — |
| DDPG+HER, obstacles, 150k² | 27.7 | 30.0 | — | — | 27.7 | 16.0 | — | 33.7 | 21.0 | — |

¹ Every scene from random starts; from the fixed start it parks in 68.0%.
² The training scene is 10 cars + 5 trees; in the empty lot they park in 69.0% (SAC+HER) and 40.0%
(DDPG+HER).

SAC+HER leads every scene up to 2 m of noise; the other strict-scene families stay within a few
points of each other, and at 5 m every family is at 0 to 3%. Strict-scene SAC+HER is ahead except
among obstacles, where the obstacle-trained SAC+HER is level with it, and from random starts,
where the random-start-trained SAC+HER leads (48.0% against 39.3%).
