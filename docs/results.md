# Results

Every run uses the shared pipeline (`poe train`, `poe evaluate`). Evaluation is deterministic
on the 100 fixed `TEST_SEEDS`. Model files and logs are kept under `results/`, which git
ignores, so the numbers are recorded here.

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
