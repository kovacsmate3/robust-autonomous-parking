# The parking environment

`RobustParkingEnv` (`src/autonomous_parking/environments/parking_env.py`) subclasses
HighwayEnv's `ParkingEnv`. Its additions are all opt-in: with no config it is `parking-v0`, and
`tests/test_environment.py` checks that both produce the same spaces, config and rollouts.

This page describes what we inherit. The numbers were measured by running the environment
with HighwayEnv 1.12.1, not copied from its documentation.

## The scene

Positions are in metres. On screen, `x` grows to the right and `y` grows **downwards**. A
heading of 0 points along `+x`, and a positive heading turns clockwise on screen.

- **Parking lot:** 28 spots in two rows of 14. Each spot is 4 m wide and 8 m long. The rows
  span `x` from -28 to 28, at `y` from 10 to 18 and from -18 to -10.
- **Walls:** a 70 m by 42 m rectangle around the lot, at `x = ±35` and `y = ±21`.
- **Car:** 5 m long and 2 m wide. It starts at `(0, 0)` (or a random position with
  `random_start`) with speed 0 and a heading drawn uniformly from the full circle.
- **Goal:** the centre of one spot, drawn at random. `x` is one of -26, -22, ..., 26 and `y`
  is 14 or -14. The goal heading points at the nearer wall (+90 degrees in the `y = 14` row,
  -90 degrees in the `y = -14` row), so the car has to drive in nose first.
- **Parked vehicles:** `vehicles_count` other spots, drawn at random, each hold a stationary
  vehicle. The default is 0.

Only the start heading, the goal spot and the parked spots are random. The opt-in keys under
[Randomization](#randomization) add more.

## Randomization

Three config keys, all off by default, so `RobustParkingEnv()` is still `parking-v0`. They are
read with `config.get`, so they do not appear in `env.config` unless set.

| Key | Default | When set |
| --- | --- | --- |
| `random_start` | `false` | The car starts at a uniformly drawn position with `\|x\| <= 30`, `\|y\| <= 17`, instead of `(0, 0)`. Positions where it would come within 1 m of a parked vehicle, or lie within 5 m of the goal centre, are redrawn. The heading is drawn as before. |
| `vehicles_count_range` | `null` | `[low, high]`: each episode draws the number of parked vehicles uniformly from `low` to `high`, both included. It overrides `vehicles_count`. At most 26 spots are free. |
| `trees_count` | `0` | Plants this many trees: 2 m by 2 m static obstacles (`Tree`, a HighwayEnv `Obstacle`) at uniformly drawn positions with `\|x\| <= 30`, `\|y\| <= 17`, in the aisle or in empty spots. Positions within 1 m of a vehicle or another tree, or in the 8 m wide strip from the goal spot to the aisle centre, are redrawn, so the goal can always be approached head-on. A tree hit is a crash, and the LiDAR of `observation.proximity` sees trees. They are drawn as yellow squares, like walls. |

The start area keeps the whole car inside the walls for any heading. It includes the aisle and
the empty spots. The 1 m clearance (`START_CLEARANCE`) is checked against each parked vehicle
and tree enlarged by 1 m on every side, so the gap to its outline is at least 1 m. Trees are
planted before the random start is drawn.

```python
env = RobustParkingEnv({"random_start": True, "vehicles_count_range": [0, 10], "trees_count": 5})
```

All draws come from `env.np_random`, so a seed still fixes the whole scenario: start pose, goal,
parked vehicles and trees.

### Train and test seeds

`autonomous_parking.environments.seeds` defines two disjoint ranges:

| Name | Seeds | Use |
| --- | --- | --- |
| `TRAIN_SEEDS` | 0 to 999 999 | seeds for training resets |
| `TEST_SEEDS` | 1 000 000 to 1 009 999 | held-out evaluation, one seed per episode |

Evaluation resets every episode with its own seed from `TEST_SEEDS`, so each test scenario is
fixed and the same for every algorithm. Training seeds its environments from `TRAIN_SEEDS`.
Unseeded resets continue the stream of the last seed, so an exact repeat of a test scenario
during training would be a coincidence of continuous start poses, which practically never
happens. Seeding every training reset from `TRAIN_SEEDS` rules it out completely.

## Observation

A `Dict` with three entries, each a `Box(-inf, inf, (6,), float64)`:

| Key | Content |
| --- | --- |
| `observation` | state of the car |
| `achieved_goal` | the same six numbers as `observation` |
| `desired_goal` | state of the goal, in the same format |

The six features and what each is divided by:

| Index | Feature | Meaning | Divided by |
| --- | --- | --- | --- |
| 0 | `x` | position | 100 |
| 1 | `y` | position | 100 |
| 2 | `vx` | `speed * cos(heading)` | 5 |
| 3 | `vy` | `speed * sin(heading)` | 5 |
| 4 | `cos_h` | cosine of the heading | 1 |
| 5 | `sin_h` | sine of the heading | 1 |

The goal has zero velocity, so `desired_goal[2:4]` is always 0.

Things to keep in mind:

- **Walls, parked vehicles and trees are not observed.** With `vehicles_count > 0` or
  `trees_count > 0` the agent cannot see what it must avoid. The opt-in proximity observation below fixes this.
- **The bounds are infinite.** Gymnasium's environment checker warns about this.

### Proximity observation (opt-in)

Adding a `proximity` block to the observation config appends LiDAR distances to the
`observation` entry:

```yaml
observation:
  type: KinematicsGoal
  features: {x: 100, y: 100, vx: 5, vy: 5, cos_h: 1, sin_h: 1}
  normalize: false
  proximity:
    cells: 16          # number of rays
    maximum_range: 60  # m; a ray that hits nothing within this range reads 1
    ego_frame: false   # optional; true: rays turn with the car and start at its outline
```

- `observation` becomes `Box((6 + cells,), float64)`: the six features, then one distance per
  ray. The distances are bounded to `[0, 1]` in the space; the six features stay unbounded.
- Each distance is the free space along the ray in metres divided by `maximum_range`. A crash
  (the car overlapping an obstacle) reads 0.
- The rays are fixed in the **world frame**, not the car's. Ray `i` points at angle
  `i * 360 / cells` degrees from `+x` (with `y` downwards on screen, ray `cells / 4` points
  down) and measures the distance to the nearest obstacle it hits. The car's heading is
  still in `cos_h`/`sin_h`.
- Walls, parked vehicles and trees are seen; the goal marker is not. From the start at `(0, 0)`
  the wall ahead along `+x` reads `34.5 / 60` and the one along `+y` reads `20.5 / 60`.
- `achieved_goal` and `desired_goal` are unchanged, and so are rewards and success, which
  HighwayEnv computes from a separate observation. HER still works.
- With `ego_frame: true` (used by `configs/environment_obstacles_strict.yaml`, with a 20 m range),
  ray `i` points at `i * 360 / cells` degrees from the car's heading, so ray 0 looks straight
  ahead and ray `cells / 2` straight back, and each distance is measured from the car's outline
  (a 5 m by 2 m rectangle) instead of its centre, so 0 means touching. These distances are
  computed by `ray_box_distances`, not HighwayEnv, and see every obstacle the ray hits within
  range, so the range can be short.
- **Without `ego_frame`, keep `maximum_range` at 60 m.** HighwayEnv's `LidarObservation`, which computes the
  distances, skips any obstacle whose centre is beyond the range, even if part of it is
  closer. The walls are 70 m and 42 m long, so with a 20 m range a car at `(22, 18)` reads 1 on
  every ray although a wall is 2.5 m away. At 60 m the only effect is that a side wall 56 to
  60 m away can read 1.
- HighwayEnv's viewer does not draw the rays.
- The demonstration environment (`docs/human-demonstrations.md`) uses this observation with
  16 rays and a 60 m range.

### Sensor noise (opt-in)

`observation_noise` adds Gaussian noise to the car's own state as the policy sees it. Its value
is the standard deviation as a fraction of each feature's scale. The default 0 keeps the
observation exact and draws nothing from `np_random`, so the environment stays `parking-v0`.
Like the randomization keys, it is read with `config.get` and is absent from `env.config`
unless set.

```python
env = RobustParkingEnv({"observation_noise": 0.02})
```

```bash
uv run poe evaluate --run results/models/sac-her-seed0 --set observation_noise=0.02 \
  --output results/models/sac-her-seed0/evaluation-noise-0.02
```

- **Noisy:** `observation` and `achieved_goal`, plus the LiDAR distances of
  `observation.proximity`. **Exact:** `desired_goal`, since the target spot is given, not
  measured.
- The car's state gets one draw per step, added to both `observation` and `achieved_goal`, so
  the two stay equal as in `parking-v0`. They are one reading of one sensor; two independent
  draws would let the policy average the noise away.
- Each LiDAR distance gets its own draw and is then clipped to `[0, 1]`, so a ray never reads
  below 0 or beyond its range and the observation stays in the observation space.
- The noise is drawn afresh on every `reset` and `step`, independently between steps: no bias
  and no drift.
- It comes from `env.np_random` after the scene is built, so `reset(seed=...)` reproduces the
  noise as well, and a test seed gives the same scenario at every noise level.
- **Reward, success and metrics use the true state.** HighwayEnv computes the reward,
  termination and `info["is_success"]` from a separate internal observation
  (`observation_type_parking`), which gets no noise, and `poe evaluate` measures the errors on
  the vehicle itself. Only the policy's input changes.
- When training with noise, HER relabels with the noisy `achieved_goal`, so the rewards it
  recomputes with `compute_reward` are noisy too, although the step reward is not.

**Why a fraction of the scale.** The policy sees every feature divided by its scale, so the
value is the size of the noise in the units the network receives, the same for every input.
One number then covers every feature, including any feature list or LiDAR range a config
chooses, and a sweep has a single axis. In physical units:

| `observation_noise` | `x`, `y` | `vx`, `vy` | Heading (about) | LiDAR distance, 60 m / 20 m range |
| --- | --- | --- | --- | --- |
| 0.01 | 1 m | 0.05 m/s | 0.6° | 0.6 m / 0.2 m |
| 0.02 | 2 m | 0.1 m/s | 1.1° | 1.2 m / 0.4 m |
| 0.05 | 5 m | 0.25 m/s | 2.9° | 3 m / 1 m |
| 0.1 | 10 m | 0.5 m/s | 5.7° | 6 m / 2 m |

Independent noise on `cos_h` and `sin_h` turns the heading by about `observation_noise`
radians. A LiDAR distance gets `observation_noise` times `maximum_range`, whichever way the
distances are computed. With HighwayEnv's scales the noise is largest on the position: at 0.01 the car is
already misplaced by 1 m, against a 4 m wide spot and a 1.44 m success tolerance across it,
while heading and speed are barely disturbed. A sweep over this key therefore mainly measures
robustness to localization error.

## Action

A `Box(-1, 1, (2,), float32)`:

| Index | Control | -1 | +1 |
| --- | --- | --- | --- |
| 0 | acceleration | -5 m/s² (brake, then reverse) | +5 m/s² |
| 1 | steering angle | -45 degrees (left) | +45 degrees (right) |

Values outside `[-1, 1]` are clipped. The action space is continuous and the same for every
algorithm.

## Dynamics and timing

The car follows a kinematic bicycle model with steering angle `d`, acceleration `a`, speed
`v`, heading `h` and car length `L = 5` m:

```text
beta = atan(0.5 * tan(d))
x'   = v * cos(h + beta)
y'   = v * sin(h + beta)
h'   = v * sin(beta) / (L / 2)
v'   = a
```

- The simulation runs at 15 Hz and the agent acts at 5 Hz. One `step()` holds the action for
  3 simulation steps, which is 0.2 s.
- One step of full throttle from rest gives 1.0 m/s; one step of full brake gives -1.0 m/s.
  Negative speed is reverse.
- At 5 m/s, one step of full steering turns the car by 10.25 degrees.
- Speed is limited to ±40 m/s, far above anything useful in the lot.
- Without rendering, a single environment ran at about 160 steps per second on the machine
  used for this milestone.

## Reward

```text
reward = -(w . |achieved_goal - desired_goal|) ** 0.5  +  collision_reward * crashed
w      = [1, 0.3, 0, 0, 0.02, 0.02]
```

- The first term is the goal term. It is 0 on the goal and negative elsewhere; at the start
  of an episode it lies between about -0.25 and -0.6, depending on the goal spot.
- Because the features are scaled, 1 m of `x` error costs 0.01 inside the root and 1 m of
  `y` error costs 0.003. Velocity has weight 0.
- `collision_reward` is added on the step in which the car has crashed. A crash ends the
  episode, so it is paid once. It is -5 in `parking-v0`, in `RobustParkingEnv()` with no
  config and in `configs/environment.yaml`, the config we train with (see below).
- There is no success bonus by default. Reaching the goal is rewarded only by ending the stream
  of negative goal terms, which near the goal is worth little (at -0.14 per step and
  gamma 0.95, about 2.8). The opt-in `success_reward` (below) adds a bonus.

`compute_reward(achieved_goal, desired_goal, info)` accepts batches, with one `info` dict per
row. By default (and in `parking-v0`) it returns only the goal term, so the step reward equals
it except on a crash. Hindsight Experience Replay recomputes rewards with `compute_reward`, so
relabelled crash transitions would lose the collision penalty. With
`collision_in_compute_reward: true`, as in `configs/environment.yaml`, it also adds
`collision_reward` when `info["crashed"]`, so it equals the step reward on every step. The step
reward itself is unchanged, so this does not affect PPO. HER must then store the step infos
(`copy_info_dict`, which `poe train` sets whenever HER is configured).

### Reward variants (#12)

Two opt-in keys change the reward the agent learns from. Their defaults leave it unchanged.
Success is always judged on the goal term with `reward_weights`, so runs with different
variants are compared on the same definition of parked.

- `success_reward` (default 0) is added for every pose that passes the success check,
  tolerances included; see [Stricter success](#stricter-success-success-reward-and-reverse-parking-opt-in)
  for the details and its old name, `reward_success_bonus`.
- `reward_heading_weight` (default null) replaces the `cos_h` and `sin_h` weights in the
  reward. With 0.1 instead of 0.02, a 10° heading error costs as much as 1.9 m of `x` error
  instead of 0.4 m.

Both are part of `compute_reward`, so they stay valid when HER relabels goals. To train with
one, pass it to `poe train`, e.g. `--set success_reward=5`.

How the pieces relate:

- **Success sits on the same scale as the goal term.** The episode succeeds once the goal
  term rises above `-success_goal_reward` = -0.12 (see below). Every step before that costs
  between 0.12 and at most about 0.88, the largest goal distance the walls allow.
- **With -5, a crash is cheaper than a timeout.** -5 equals roughly 8 to 20 steps at the
  start distance, while a 500-step timeout there costs about -125 to -300. An agent that
  cannot yet park scores better by driving into a wall early than by searching for the spot.
- **A large penalty stops agents from learning to park.** `configs/environment.yaml` used
  -500 until #15, so that every crash returned less than any timeout (about -440 at worst).
  Under it PPO, SAC and SAC+HER all learned to stop crashing and then wait out the episode,
  with 0% success. With HighwayEnv's SAC+HER settings (one seed, 50k steps), success over the
  last 10k training steps was 97% at -5, 21% at -20, 5% at -50 and 0% at -100 and -500. At -5
  the agent crashed in only 3% of those episodes, so the cheap crash did not become a
  shortcut once it could park. With SB3's default SAC settings it did (98% crashes), so the
  hyperparameters matter as well. Human demonstrations recorded before the change keep
  -500 crash returns, since each recording stores its own config.
- **Stricter success does not change the reward.** The tolerances below only decide when an
  episode counts as parked and ends. Velocity has weight 0, so the reward gives no signal to
  slow down; a speed tolerance makes success harder without telling the agent why. The strict
  configs of #54 therefore weight `vx` and `vy` as well.

## End of an episode

| Flag | When |
| --- | --- |
| `terminated` | the car crashed into a wall or a parked vehicle, or the goal was reached |
| `truncated` | 100 s of simulated time have passed, which is 500 steps |

`info` contains `is_success`, `crashed`, `speed` and `action`.

**Success** means the goal term is above -0.12, that is, the weighted error is below 0.0144.
With the other errors at zero, this allows:

| Error | Largest value that still counts as success |
| --- | --- |
| across the spot (`x`) | 1.44 m |
| along the spot (`y`) | 4.80 m |
| heading | 33.6 degrees |

Two consequences of this definition:

- **Speed is ignored.** A car passing over the goal at 10 m/s counts as parked.
- **Direction matters.** A car on the goal but facing the opposite way does not succeed
  (`reverse_parking` below lifts this).

These tolerances are loose for a 4 m by 8 m spot.

### Stricter success, success reward and reverse parking (opt-in)

Five config keys change when a pose counts as parked and what parking earns. Their defaults
leave `RobustParkingEnv()` at the baseline above.

| Key | Default | When set |
| --- | --- | --- |
| `success_position_tolerance` | `null` | success also requires the distance from the car centre to the spot centre ≤ value, in m |
| `success_heading_tolerance_degrees` | `null` | success also requires the absolute heading error ≤ value, in degrees |
| `success_speed_tolerance` | `null` | success also requires the absolute speed ≤ value, in m/s |
| `reverse_parking` | `false` | a car facing out of the spot (backed in) counts as well: the goal term takes the better of the goal heading and its opposite, and the heading error is measured to the nearer of the two |
| `success_reward` | `0` | added to the reward for every pose that passes the success check, so on the step that succeeds |

- The tolerances are added **on top of** the goal-term test, never instead of it, so success
  can only get stricter: a loose tolerance never admits a pose the baseline rejects. A value
  exactly at the tolerance counts as success.
- The errors are computed from `achieved_goal` and `desired_goal` of HighwayEnv's internal
  goal observation (`ParkingEnv.PARKING_OBS`), which is fixed and independent of the
  configured `observation`.
- Termination and `info["is_success"]` both use this check, so a stricter success also keeps
  the episode running until the car really is parked.
- A speed tolerance alone does not teach the agent to stop; give `vx` and `vy` a weight in
  `reward_weights` as well, as the strict configs below do.
- `success_reward` is paid where the whole check passes, tolerances included, and is part of
  `compute_reward`, so HER's relabelled goals earn it too. Success ends the episode, so a real
  episode pays it once. HER's relabelled transitions keep the stored `done` flag, though, so a
  car that stands at a relabelled goal earns the bonus at every step; with a bonus of 5,
  SAC+HER parked less often (see `docs/results.md`). The key was called
  `reward_success_bonus` in #12; that name is still accepted, with a warning, and means the
  same, so the three `sac-her-success-bonus` runs evaluate unchanged. `reward_heading_weight`
  never enters the success check.
- `reverse_parking` changes the reward and the success check together, so a run with it is
  judged on a different definition of parked than a run without.

Two configs set the strict check, for the strict-success experiments of
[#54](https://github.com/adorjannm/EIENAP9-project/issues/54):

| Config | Scene | Differences from its base |
| --- | --- | --- |
| `configs/environment_strict.yaml` | empty lot | `configs/environment.yaml` with tolerances of 1 m, 10 degrees and 0.5 m/s and `reward_weights: [1, 0.3, 0.05, 0.05, 0.02, 0.02]` |
| `configs/environment_obstacles_strict.yaml` | 10 parked cars, 5 trees | `configs/environment_obstacles.yaml` with the same tolerances, `reverse_parking: true`, `reward_weights: [1, 0.3, 0.02, 0.02, 0.02, 0.02]` and an ego-frame LiDAR with a 20 m range |

Both keep `success_reward: 0`; `poe train --set success_reward=2` adds the bonus.
`configs/environment.yaml` and `configs/environment_obstacles.yaml` keep the baseline success,
so the results recorded with them reproduce. For comparison, the human-demonstration benchmark
uses 0.75 m, 10 degrees and 0.2 m/s, plus containment in the spot and a 1 s hold.

### Counting outcomes

An episode ends in exactly one of these ways for the evaluation metrics:

| Outcome | Test on the last step |
| --- | --- |
| collision | `info["crashed"]` |
| success | `info["is_success"]` and not crashed |
| timeout | `truncated` and neither of the above |

A car can be crashed while inside the success tolerances, for example after touching a
parked neighbour; counting it as a collision keeps the two rates disjoint.

## Reproducibility

- `env.reset(seed=42)` always produces the same scenario, on the same or a new environment.
- Resets without a seed continue the random stream, so `reset(seed=s)` followed by any number
  of `reset()` calls gives the same sequence of scenarios every time.
- The same seed and the same actions give the same observations and rewards.

Two details behave differently:

- **`reset()` replaces `env.action_space`.** Seeding the action space only lasts until the
  next reset; seed it again after each reset if you sample from it.
- **`info["action"]` returned by `reset()` is random** and does not depend on the seed.
  Compare observations, not reset infos.

## `parking-v0` and `parking-parked-v0`

`parking-parked-v0` is `parking-v0` with `vehicles_count: 10`. Its observation, action and
reward are identical, so the ten parked vehicles are obstacles the agent cannot see.

Its class takes no arguments, so `gym.make("parking-parked-v0", render_mode=...)` and
`gym.make("parking-parked-v0", config=...)` both fail. We get the same scene from our own
class instead:

```python
env = RobustParkingEnv({"vehicles_count": 10}, render_mode="human")
```

## Configuration

`configs/environment.yaml` lists the settings that define the task. Pass them as a dict:

```python
env = RobustParkingEnv(load_config("configs/environment.yaml"))
```

- **`observation.features` maps each feature to its scale.** `RobustParkingEnv` turns it into
  HighwayEnv's parallel `features` and `scales` lists. The order of the keys is the order of
  the observation vector.
- **Nested settings are replaced, not merged.** Passing `{"observation": {...}}` replaces the
  whole observation config, so always give every key of a nested block.
- **The steering range is set under `action`.** HighwayEnv's parking config also has a
  top-level `steering_range` key, but nothing reads it.
- Rendering and manual-control keys keep HighwayEnv's defaults unless a script sets them.

## Extending the environment

`AbstractEnv.__init__` calls `reset()`. Any attribute that `_reset()` needs must therefore be
set **before** `super().__init__()` in `RobustParkingEnv.__init__`.

Each planned feature has a natural place:

| Feature | Override or change |
| --- | --- |
| Reward variants | `compute_reward`, `_reward` |
| Success and failure conditions | `_is_success`, `_is_terminated`, `_is_truncated` |
| Random start poses, targets and obstacles; curriculum stages | `_create_vehicles`, `_create_road`, new keys in `default_config` |
| LiDAR or proximity observations | the `observation` config and `define_spaces` |
| Sensor noise | `reset` and `step`, on what they return |
| Extra evaluation metrics | `_info` |

Add each feature as a config key whose default leaves the behaviour unchanged, so that
`RobustParkingEnv()` stays equal to `parking-v0` and remains the baseline.
