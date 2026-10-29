"""Tests for the loose, strict and stable success definitions (#54)."""

import numpy as np
import pytest

from autonomous_parking.evaluation.definitions import (
    loose_success,
    stable_success,
    strict_success,
)

AT_REST = (0.0, 0.0, 0.0)  # on the spot centre, heading 0, speed 0: strict under the defaults
REWARD_WEIGHTS = np.array([1, 0.3, 0, 0, 0.02, 0.02])
SCALES = np.array([100, 100, 5, 5, 1, 1])


def goal_term(x: float, y: float, heading: float) -> float:
    """HighwayEnv's goal term for the goal at the origin, heading 0."""
    achieved = np.array([x, y, 0, 0, np.cos(heading), np.sin(heading)]) / SCALES
    desired = np.array([0, 0, 0, 0, 1, 0]) / SCALES
    return -np.power(np.dot(np.abs(achieved - desired), REWARD_WEIGHTS), 0.5)


def trajectory(*steps: tuple[float, float, float], crashed_at: int | None = None) -> dict:
    """Steps of (y, heading, speed) with the goal at the origin, heading 0; x stays 0.
    Row 0 is a start 20 m away, as the evaluation logs the reset state first."""
    rows = [(20.0, 0.0, 0.0), *steps]
    y, heading, speed = (np.array(column) for column in zip(*rows, strict=True))
    return {
        "x": np.zeros_like(y),
        "y": y,
        "vx": speed * np.cos(heading),
        "vy": speed * np.sin(heading),
        "heading": heading,
        "goal_x": np.zeros_like(y),
        "goal_y": np.zeros_like(y),
        "goal_heading": np.zeros_like(y),
        "crashed": np.arange(len(rows)) >= (len(rows) if crashed_at is None else crashed_at),
        "goal_term": np.array(
            [goal_term(0, y_i, h_i) for y_i, h_i in zip(y, heading, strict=True)]
        ),
    }


def test_drive_through_at_speed_is_loose_only() -> None:
    through = trajectory((6.0, 0.0, 9.0), (3.0, 0.0, 9.0), (-1.0, 0.0, 9.0))
    assert loose_success(through) == (True, 2)  # 3 m off in y is within the loose 4.8 m
    assert strict_success(through) == (False, None)
    assert stable_success(through) == (False, None)


def test_stopping_in_the_spot_then_leaving_is_strict_but_not_stable() -> None:
    stop_and_go = trajectory((3.0, 0.0, 2.0), AT_REST, AT_REST, (3.0, 0.0, 2.0))
    assert loose_success(stop_and_go) == (True, 1)
    assert strict_success(stop_and_go) == (True, 2)
    assert stable_success(stop_and_go) == (False, None)
    assert stable_success(stop_and_go, k=2) == (True, 3)


def test_five_step_hold_is_stable() -> None:
    hold = trajectory((3.0, 0.0, 2.0), *[AT_REST] * 5)
    assert strict_success(hold) == (True, 2)
    assert stable_success(hold) == (True, 6)
    assert stable_success(hold, k=6) == (False, None)


@pytest.mark.parametrize("crashed_at", [2, 1, 0])
def test_a_crash_never_succeeds(crashed_at: int) -> None:
    hold = trajectory((3.0, 0.0, 2.0), *[AT_REST] * 5, crashed_at=crashed_at)
    assert loose_success(hold) == (crashed_at > 1, 1 if crashed_at > 1 else None)
    assert strict_success(hold) == (False, None)
    assert stable_success(hold) == (False, None)


def test_a_crash_after_the_first_touch_keeps_the_earlier_verdict() -> None:
    # The episode would have ended at the touch under loose termination, so the verdict must
    # not depend on what the rollout does afterwards.
    through = trajectory((2.0, 0.0, 9.0), (-10.0, 0.0, 9.0), crashed_at=2)
    assert loose_success(through) == (True, 1)
    assert strict_success(through) == (False, None)


def test_backed_in_hold_counts_only_with_reverse_parking() -> None:
    backed_in = trajectory(*[(0.0, np.pi - np.radians(5), 0.0)] * 5)
    assert strict_success(backed_in) == (False, None)
    assert stable_success(backed_in) == (False, None)
    assert strict_success(backed_in, reverse_parking=True) == (True, 1)
    assert stable_success(backed_in, reverse_parking=True) == (True, 5)
    assert strict_success(backed_in, h=4.0, reverse_parking=True) == (False, None)


def test_thresholds_are_inclusive() -> None:
    at_limits = trajectory((1.0, np.radians(10), 0.5))
    assert strict_success(at_limits) == (True, 1)
    assert strict_success(at_limits, p=0.99) == (False, None)
    assert strict_success(at_limits, h=9.9) == (False, None)
    assert strict_success(at_limits, v=0.49) == (False, None)
    assert loose_success(at_limits) == (True, 1)
    assert loose_success(at_limits, threshold=0.0) == (False, None)
