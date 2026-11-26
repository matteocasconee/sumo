# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

from dataclasses import dataclass
from typing import Any

import numpy as np
from judo.utils.fields import np_1d_field
from mujoco import MjData, MjModel

from sumo import MODEL_PATH
from sumo.tasks.push_objects import load_push_object, quat_yaw
from sumo.tasks.spot.spot_base import SpotBase
from sumo.tasks.spot.spot_constants import (
    LEGS_STANDING_POS,
    STANDING_HEIGHT,
)
from sumo.tasks.spot.spot_push import (
    SpotPushConfig,
    goal_distance_reward,
    gripper_distance_reward,
    object_linear_velocity_reward,
)

# Spot and the floor; the pushed object is loaded from its own file and attached in _process_spec.
XML_PATH = str(MODEL_PATH / "xml/spot_tasks/spot_object_push.xml")
T_SHAPE_PATH = str(MODEL_PATH / "xml/objects/t_shape/t_shape.xml")

RADIUS_MIN = 1.0
RADIUS_MAX = 2.0
DEFAULT_T_HEIGHT = 0.0

# Success condition tolerances
POSITION_TOLERANCE = 0.1
YAW_TOLERANCE = np.deg2rad(15.0)  # success tolerance on the goal yaw, with modified_reward only
VELOCITY_TOLERANCE = 0.05
SPOT_FALLEN_THRESHOLD = 0.35


@dataclass
class SpotTPushConfig(SpotPushConfig):
    """Config for pushing an object to a goal position, with the paper's Move reward (Eq. 3)."""

    goal_position: np.ndarray = np_1d_field(
        np.array([0.0, 0.0, DEFAULT_T_HEIGHT], dtype=np.float64),
        names=["x", "y", "z"],
        mins=[-5.0, -5.0, 0.0],
        maxs=[5.0, 5.0, 1.0],
        steps=[0.1, 0.1, 0.05],
        vis_name="t_goal_position",
        xyz_vis_indices=[0, 1, 2],
        xyz_vis_defaults=[0.0, 0.0, DEFAULT_T_HEIGHT],
    )


class SpotTPush(SpotBase[SpotTPushConfig]):
    """Task getting Spot to push a T-shaped block to a goal position."""

    name = "spot_t_push"
    config_t: type[SpotTPushConfig] = SpotTPushConfig
    config: SpotTPushConfig

    # Scene, and the pushed object: an MJCF or URDF file, used as-is, and the name of its body in that file.
    # Subclasses swap these to push other objects with the same reward.
    model_path: str = XML_PATH
    object_path: str = T_SHAPE_PATH
    object_name: str = "t_shape"
    # Where to add the "site_object" site (gripper-proximity target, used by the Spot sensors) if the file has none.
    object_site_pos: tuple[float, float, float] | None = None
    # Geometry scale of the object, and its total mass in kg (None: the mass from the object file).
    t_scale: float = 1.0
    t_mass: float | None = None
    radius_min: float = RADIUS_MIN
    radius_max: float = RADIUS_MAX
    # Modified reward (off by default; scripts/benchmark.py --modified-reward turns it on): the paper's Move reward
    # plus a yaw-alignment term w_orientation * (1 - cos(yaw - goal_yaw)), and success also requires the goal yaw.
    modified_reward: bool = False
    w_orientation: float = 30.0
    goal_yaw: float = 0.0

    def __init__(self, config: SpotTPushConfig | None = None) -> None:
        super().__init__(model_path=self.model_path, use_arm=True, config=config)

        self.body_pose_start = self.get_joint_position_start_index("base")
        self.object_pose_start = self.get_joint_position_start_index(f"{self.object_name}_joint")
        self.object_vel_start = self.get_joint_velocity_start_index(f"{self.object_name}_joint")
        self.end_effector_to_object_start = self.get_sensor_start_index("sensor_arm_link_fngr")

    def _process_spec(self) -> None:
        """Attach the object from ``object_path``, with ``t_scale`` and ``t_mass`` applied, before compiling."""
        super()._process_spec()
        self.spec.attach(load_push_object(self), frame=self.spec.worldbody.add_frame(), prefix="")

    def reward(
        self,
        states: np.ndarray,
        sensors: np.ndarray,
        controls: np.ndarray,
        system_metadata: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Goal distance, gripper distance, and object velocity (paper Eq. 3); plus yaw alignment if modified_reward."""
        batch_size = states.shape[0]

        qpos = states[..., : self.model.nq]
        object_pos = qpos[..., self.object_pose_start : self.object_pose_start + 3]
        object_linear_velocity = states[..., self.object_vel_start : self.object_vel_start + 3]

        end_effector_to_object = sensors[..., self.end_effector_to_object_start : self.end_effector_to_object_start + 3]
        gripper_proximity_reward = gripper_distance_reward(
            self.config,
            np.linalg.norm(end_effector_to_object, axis=-1),
        )
        goal_reward = goal_distance_reward(self.config, object_pos)
        object_linear_velocity_penalty = object_linear_velocity_reward(self.config, object_linear_velocity)

        assert gripper_proximity_reward.shape == (batch_size,)
        assert object_linear_velocity_penalty.shape == (batch_size,)
        assert goal_reward.shape == (batch_size,)
        reward = goal_reward + gripper_proximity_reward + object_linear_velocity_penalty
        if self.modified_reward:
            # 1 - cos is smooth, wraps at +-pi, and equals 1 at a 90 degree error.
            object_quat = qpos[..., self.object_pose_start + 3 : self.object_pose_start + 7]
            yaw_error = quat_yaw(object_quat) - self.goal_yaw
            reward = reward - self.w_orientation * (1.0 - np.cos(yaw_error)).mean(axis=-1)
        return reward

    @property
    def reset_pose(self) -> np.ndarray:
        """Reset pose of robot and object."""
        # Sample object position in annulus, with a random yaw
        radius = self.radius_min + (self.radius_max - self.radius_min) * np.random.rand()
        theta = 2 * np.pi * np.random.rand()
        object_pos = np.array([radius * np.cos(theta), radius * np.sin(theta)]) + 0.1 * np.random.randn(2)
        object_yaw = np.random.uniform(-np.pi, np.pi)

        object_pose = np.array([*object_pos, DEFAULT_T_HEIGHT, np.cos(object_yaw / 2), 0, 0, np.sin(object_yaw / 2)])

        # Place robot at random x and y
        robot_pose_xy = np.random.uniform(-0.5, 0.5, 2)
        random_yaw_robot = np.random.uniform(0, 2 * np.pi)
        robot_pose_orientation = np.array([np.cos(random_yaw_robot / 2), 0, 0, np.sin(random_yaw_robot / 2)])
        robot_pose = np.array([*robot_pose_xy, STANDING_HEIGHT, *robot_pose_orientation])

        return np.array([*robot_pose, *LEGS_STANDING_POS, *self.reset_arm_pos, *object_pose])

    def success(self, model: MjModel, data: MjData, metadata: dict[str, Any] | None = None) -> bool:
        """Check if the object is at the goal position (and goal yaw, with modified_reward) and at rest."""
        object_pos = data.qpos[self.object_pose_start : self.object_pose_start + 3]
        object_vel = data.qvel[self.object_vel_start - self.model.nq : self.object_vel_start - self.model.nq + 3]
        goal_pos = np.array(self.config.goal_position)
        position_check = np.linalg.norm(object_pos - goal_pos, axis=-1, ord=np.inf) < POSITION_TOLERANCE
        velocity_check = np.linalg.norm(object_vel, axis=-1) < VELOCITY_TOLERANCE
        if self.modified_reward:
            yaw_diff = quat_yaw(data.qpos[self.object_pose_start + 3 : self.object_pose_start + 7]) - self.goal_yaw
            position_check = position_check and abs(np.arctan2(np.sin(yaw_diff), np.cos(yaw_diff))) < YAW_TOLERANCE
        return bool(position_check and velocity_check)

    def failure(self, model: MjModel, data: MjData, metadata: dict[str, Any] | None = None) -> bool:
        """Check if Spot has fallen."""
        body_height = data.qpos[self.body_pose_start + 2]
        return bool(body_height <= SPOT_FALLEN_THRESHOLD)


class SpotTPushLarge(SpotTPush):
    """Push-T with the T scaled up 5x (1.5 m crossbar, 1.25 m stem, 0.4 m thick)."""

    name = "spot_t_push_large"
    t_scale = 2.5
    t_mass = 2.0
    # The large T reaches ~1.1 m from its origin, so start it farther from Spot.
    radius_min = 2.5
    radius_max = 3.5


__all__ = ["SpotTPush", "SpotTPushConfig", "SpotTPushLarge"]
