# Results

Every run uses the shared pipeline (`poe train`, `poe evaluate`). Evaluation is deterministic
on the 100 fixed `TEST_SEEDS`. Model files and logs are kept under `results/`, which git
ignores, so the numbers are recorded here.

The trained SAC and DDPG models are attached to the
[`models-sac-ddpg` release](https://github.com/adorjannm/EIENAP9-project/releases/tag/models-sac-ddpg),
the models trained with parked cars and trees (#49) to the
[`models-obstacles` release](https://github.com/adorjannm/EIENAP9-project/releases/tag/models-obstacles).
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
test results range from 0% to 50%. PPO does not learn in 200 000 steps, as in the empty lot.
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
because reaching it earned nothing extra. `configs/environment_obstacles.yaml` now requires
1 m, 10 degrees and 0.5 m/s, accepts either heading (`reverse_parking`), adds `success_reward: 2`
and weights `vx`/`vy` 0.02 in the reward. Commit `b6cf776`, with the curriculum.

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
