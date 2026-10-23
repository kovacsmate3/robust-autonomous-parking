# Results

Every run uses the shared pipeline (`poe train`, `poe evaluate`). Evaluation is deterministic
on the 100 fixed `TEST_SEEDS`. Model files and logs are kept under `results/`, which git
ignores, so the numbers are recorded here.

## Baseline PPO (#14)

Unchanged `configs/environment.yaml` and `configs/ppo.yaml` (SB3 default hyperparameters,
`MultiInputPolicy`), 200 000 steps, one environment, commit `629b479`. Each run took about
25 minutes on CPU, with three runs in parallel.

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
