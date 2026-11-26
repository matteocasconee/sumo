# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

from typing import Any, Protocol

import numpy as np

from sumo.tasks.spot.spot_constants import GRIPPER_CLOSED_POS

# Index of the gripper command in the Spot task control vector (base velocity (3) + arm (7), gripper last).
GRIPPER_CMD_INDEX = 9


class ResistanceGraspConfig(Protocol):
    resistance_threshold: float
    fully_closed_tolerance: float


class SpotResistanceGraspMixin:
    """Resistance-based grasp detection from Spot's finger joint and its command.

    If the gripper is commanded to close but stalls before fully closing, something is between the fingers.
    Robots without Spot's gripper override ``init_gripper_state`` and ``grasp_state``.
    """

    config: Any
    gripper_joint_idx: int

    def init_gripper_state(self) -> None:
        """Look up the finger joint; call after the model is compiled."""
        self.gripper_joint_idx = self.get_joint_position_start_index("arm_f1x")  # type: ignore[attr-defined]

    def grasp_state(self, qpos: np.ndarray, controls: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (is_grasping, is_false_grasp, position_error), each shaped like ``qpos[..., 0]``."""
        gripper_joint_pos = qpos[..., self.gripper_joint_idx]  # 0.0 = closed, -1.54 = open
        gripper_joint_cmd = controls[..., GRIPPER_CMD_INDEX]

        # Positive error: the gripper is more open than commanded, i.e. blocked by an object.
        position_error = gripper_joint_pos - gripper_joint_cmd
        has_resistance = position_error > self.config.resistance_threshold
        # Reaching fully closed means nothing is in the gripper.
        is_fully_closed = np.abs(gripper_joint_pos - GRIPPER_CLOSED_POS) < self.config.fully_closed_tolerance
        is_grasping = has_resistance & ~is_fully_closed
        # Commanded open but ended up closed.
        is_false_grasp = is_fully_closed & (gripper_joint_cmd < -0.5)
        return is_grasping, is_false_grasp, position_error


__all__ = ["GRIPPER_CMD_INDEX", "SpotResistanceGraspMixin"]
