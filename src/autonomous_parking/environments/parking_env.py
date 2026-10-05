"""Parking environment for the project, built on HighwayEnv's ``ParkingEnv``."""

from typing import Any

from highway_env.envs.parking_env import ParkingEnv

ENV_ID = "RobustParking-v0"


class RobustParkingEnv(ParkingEnv):
    """Goal-conditioned parking task with continuous acceleration and steering.

    With no config this behaves exactly like HighwayEnv's ``parking-v0``. Every
    project feature is added here as an opt-in config key whose default leaves
    that baseline unchanged, so experiments can switch features on one at a time.

    Planned extension points, all inherited from ``ParkingEnv``:

    * reward variants: ``compute_reward`` and ``_reward``
    * success and failure conditions: ``_is_success``, ``_is_terminated`` and
      ``_is_truncated``
    * randomized start poses, targets and obstacles, and curriculum stages:
      ``_create_vehicles``, ``_create_road`` and new keys in ``default_config``
    * LiDAR / proximity observations and sensor noise: the ``observation``
      config and ``define_spaces``
    * extra evaluation metrics: ``_info``

    Two rules keep runs reproducible and the algorithms comparable:

    * draw all randomness from ``self.np_random``, so that ``reset(seed=...)``
      reproduces a scenario;
    * keep the environment free of anything specific to PPO, SAC or DPO.
    """

    def __init__(
        self, config: dict[str, Any] | None = None, render_mode: str | None = None
    ) -> None:
        # AbstractEnv.__init__ calls reset(), so any attribute that _reset()
        # relies on must be set before this call.
        super().__init__(config=config, render_mode=render_mode)
