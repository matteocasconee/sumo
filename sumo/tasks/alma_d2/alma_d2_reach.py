# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

from dataclasses import dataclass
from typing import Any

import numpy as np
from judo.utils.fields import np_1d_field
from mujoco import MjData, MjModel

from sumo.tasks.alma_d2.alma_d2_base import AlmaD2Base, AlmaD2BaseConfig

POSITION_TOLERANCE = 0.05


@dataclass
class AlmaD2ReachConfig(AlmaD2BaseConfig):
    """Config for the Alma-D2 end-effector reaching task."""

    goal_position: np.ndarray = np_1d_field(
        np.array([0.8, 0.3, 0.8], dtype=np.float64),
        names=["x", "y", "z"],
        mins=[-3.0, -3.0, 0.0],
        maxs=[3.0, 3.0, 2.0],
        steps=[0.05, 0.05, 0.05],
        vis_name="tool_goal_position",
        xyz_vis_indices=[0, 1, 2],
        xyz_vis_defaults=[0.0, 0.0, 0.0],
    )
    w_goal: float = 20.0
    w_goal_final: float = 50.0
    w_controls: float = 1.0


class AlmaD2Reach(AlmaD2Base[AlmaD2ReachConfig]):
    """Move the tool point (end-effector flange frame, same for every variant) to a goal position.

    Works with the stub WBC (arm-only reach); with the learned WBC, targets outside the arm workspace are
    reached by also moving the base.
    """

    config_t = AlmaD2ReachConfig
    config: AlmaD2ReachConfig

    def reward(
        self,
        states: np.ndarray,
        sensors: np.ndarray,
        controls: np.ndarray,
        system_metadata: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Tool-to-goal distance (running + final), command cost, and fall penalty."""
        config = self.config
        tool_to_goal = np.linalg.norm(sensors[..., self.tool_pos_idx] - config.goal_position, axis=-1)
        goal_reward = -config.w_goal * tool_to_goal.mean(axis=-1) - config.w_goal_final * tool_to_goal[:, -1]
        reward = goal_reward + self.fall_reward(states) - config.w_controls * self.command_cost(controls)
        assert reward.shape == (states.shape[0],)
        return reward

    def success(self, model: MjModel, data: MjData, metadata: dict[str, Any] | None = None) -> bool:
        """The tool point is within ``POSITION_TOLERANCE`` of the goal."""
        tool_pos = data.sensordata[self.tool_pos_idx]
        return bool(np.linalg.norm(tool_pos - self.config.goal_position) < POSITION_TOLERANCE)


__all__ = ["AlmaD2Reach", "AlmaD2ReachConfig"]
