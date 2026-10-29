"""Three success definitions judged after the fact on one logged trajectory (#54).

A trajectory maps these keys to one value per policy step: ``x``, ``y``, ``vx``, ``vy`` and
``heading`` of the car, ``goal_x``, ``goal_y`` and ``goal_heading`` of the spot, ``crashed`` and
``goal_term``, the goal term of the reward as the environment computed it. Row ``t`` is the
state after ``t`` policy steps (row 0 the reset state), so a returned step counts policy steps.

* loose: HighwayEnv's check, the goal term above ``-threshold``; speed is ignored
* strict: position error <= ``p`` m, heading error <= ``h`` degrees and speed <= ``v`` m/s at
  the same step
* stable: strict at ``k`` consecutive steps (1 s at 5 Hz for k=5)

A definition is met at the first step that passes it with no crash at or before that step.
Nothing after that step changes the verdict, so the loose verdict of a rollout that keeps
going after the first touch equals the one an episode ending there would give.
"""

from collections.abc import Mapping, Sequence

import numpy as np

type Trajectory = Mapping[str, Sequence[float] | np.ndarray]

Verdict = tuple[bool, int | None]


def loose_success(trajectory: Trajectory, threshold: float = 0.12) -> Verdict:
    return _first(np.asarray(trajectory["goal_term"], dtype=float) > -threshold, trajectory)


def strict_success(
    trajectory: Trajectory,
    p: float = 1.0,
    h: float = 10.0,
    v: float = 0.5,
    reverse_parking: bool = False,
) -> Verdict:
    return _first(strict_mask(trajectory, p, h, v, reverse_parking), trajectory)


def stable_success(
    trajectory: Trajectory,
    p: float = 1.0,
    h: float = 10.0,
    v: float = 0.5,
    k: int = 5,
    reverse_parking: bool = False,
) -> Verdict:
    strict = strict_mask(trajectory, p, h, v, reverse_parking).astype(int)
    # Entry t: how many of the k steps ending at t are strict.
    held = np.convolve(strict, np.ones(k, dtype=int), mode="full")[: len(strict)]
    return _first(held >= k, trajectory)


def strict_mask(
    trajectory: Trajectory, p: float, h: float, v: float, reverse_parking: bool
) -> np.ndarray:
    """Whether each step passes the strict check; a crash is not considered here."""
    x, y, vx, vy, heading, goal_x, goal_y, goal_heading = (
        np.asarray(trajectory[key], dtype=float)
        for key in ("x", "y", "vx", "vy", "heading", "goal_x", "goal_y", "goal_heading")
    )
    position_error = np.hypot(x - goal_x, y - goal_y)
    heading_error = np.degrees(np.abs((heading - goal_heading + np.pi) % (2 * np.pi) - np.pi))
    if reverse_parking:
        heading_error = np.minimum(heading_error, 180 - heading_error)
    return (position_error <= p) & (heading_error <= h) & (np.hypot(vx, vy) <= v)


def _first(passed: np.ndarray, trajectory: Trajectory) -> Verdict:
    """The first step where ``passed`` holds without a crash at or before it."""
    crashed = np.maximum.accumulate(np.asarray(trajectory["crashed"], dtype=bool))
    steps = np.flatnonzero(passed & ~crashed)
    return (True, int(steps[0])) if len(steps) else (False, None)
