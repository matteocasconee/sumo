# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""G1 versions of the Spot object-push tasks (T, table, chair, U, mug, ...).

Each G1 task takes its object settings (file, scale, mass, start distance) from the matching Spot task class, so both
robots push the same object and an edit to the Spot task's ``t_scale``/``t_mass`` applies to both.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
from judo.utils.fields import np_1d_field
from mujoco import MjData, MjModel

from sumo.tasks.g1.g1_base import DEFAULT_JOINT_POSITIONS, STANDING_HEIGHT, G1Base, G1BaseConfig
from sumo.tasks.push_objects import _scaled_object_spec, load_push_object, object_footprint_radius, quat_yaw
from sumo.utils.indexing import get_pos_indices, get_sensor_indices, get_vel_indices

# Success condition tolerances (same as the Spot object-push tasks)
POSITION_TOLERANCE = 0.1
YAW_TOLERANCE = np.deg2rad(15.0)
VELOCITY_TOLERANCE = 0.05

# Objects at least this tall are pushed with the hands, lower ones with the legs/body.
ARMS_MIN_OBJECT_HEIGHT = 0.5
# Gap between the object's footprint and G1's pelvis, at reset and in the "stand behind the object" reward.
PUSH_STANDOFF = 0.35


@dataclass
class G1ObjectPushConfig(G1BaseConfig):
    """Config for pushing an object to a goal position and yaw with G1."""

    goal_position: np.ndarray = np_1d_field(
        np.array([0.0, 0.0, 0.0], dtype=np.float64),
        names=["x", "y", "z"],
        mins=[-5.0, -5.0, 0.0],
        maxs=[5.0, 5.0, 1.0],
        steps=[0.1, 0.1, 0.05],
        vis_name="goal_position",
        xyz_vis_indices=[0, 1, 2],
        xyz_vis_defaults=[0.0, 0.0, 0.0],
    )
    goal_yaw: float = 0.0
    w_goal: float = 50.0
    w_orientation: float = 30.0
    w_pelvis_proximity: float = 10.0
    w_heading: float = 10.0
    w_hand_proximity: float = 10.0
    w_object_velocity: float = 20.0
    w_controls: float = 3.0


class G1ObjectPush(G1Base[G1ObjectPushConfig]):
    """G1 pushes an object, loaded from its own file, to a goal position and orientation."""

    config_t = G1ObjectPushConfig
    config: G1ObjectPushConfig

    # Object settings (see sumo.tasks.push_objects.PushObject); set by make_g1_object_task from a Spot task.
    object_path: str
    object_name: str
    object_site_pos: tuple[float, float, float] | None = None
    t_scale: float = 1.0
    t_mass: float | None = None
    # Distance range of the object from the goal at reset.
    radius_min: float = 1.0
    radius_max: float = 2.0
    # None: use the arms when the object is at least ARMS_MIN_OBJECT_HEIGHT tall.
    use_arms: bool | None = None

    def __init__(self) -> None:
        use_arms = self.use_arms if self.use_arms is not None else _object_height(self) >= ARMS_MIN_OBJECT_HEIGHT
        self.object_reach = object_footprint_radius(self)
        super().__init__(use_left_arm=use_arms, use_right_arm=use_arms)
        self.object_pose_idx = get_pos_indices(self.model, [f"{self.object_name}_joint"])
        self.object_vel_idx = get_vel_indices(self.model, [f"{self.object_name}_joint"])
        self.left_palm_to_object_idx = get_sensor_indices(self.model, "left_palm_to_object")
        self.right_palm_to_object_idx = get_sensor_indices(self.model, "right_palm_to_object")

    def _process_spec(self) -> None:
        """Attach the object and the sensors the reward and the visualizer use."""
        self.spec.attach(load_push_object(self), frame=self.spec.worldbody.add_frame(), prefix="")
        site, framepos = mujoco.mjtObj.mjOBJ_SITE, mujoco.mjtSensor.mjSENS_FRAMEPOS
        for hand in ("left_palm", "right_palm"):
            self.spec.add_sensor(
                name=f"{hand}_to_object", type=framepos, objtype=site, objname=hand, reftype=site, refname="site_object"
            )
        self.spec.add_sensor(name="trace_pelvis", type=framepos, objtype=site, objname="site_pelvis")
        self.spec.add_sensor(name="trace_object", type=framepos, objtype=site, objname="site_object")

    def reward(
        self,
        states: np.ndarray,
        sensors: np.ndarray,
        controls: np.ndarray,
        system_metadata: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Goal position and yaw, stand behind the object facing it, hands near it, and don't fall."""
        batch_size = states.shape[0]
        config = self.config

        qpos = states[..., : self.model.nq]
        pelvis_pos = qpos[..., self.body_pose_idx[0:3]]
        pelvis_quat = qpos[..., self.body_pose_idx[3:7]]
        object_pos = qpos[..., self.object_pose_idx[0:3]]
        object_quat = qpos[..., self.object_pose_idx[3:7]]
        object_vel = states[..., self.model.nq + self.object_vel_idx[0:3]]
        goal = np.asarray(config.goal_position)

        fallen_reward = super().reward(states, sensors, controls, system_metadata)
        goal_reward = -config.w_goal * np.linalg.norm(object_pos - goal[None, None], axis=-1).mean(-1)
        orientation_reward = -config.w_orientation * (1.0 - np.cos(quat_yaw(object_quat) - config.goal_yaw)).mean(-1)

        # Stand on the far side of the object from the goal, so walking forward pushes it towards the goal.
        object_to_goal = goal[None, None, :2] - object_pos[..., :2]
        push_dir = object_to_goal / np.maximum(np.linalg.norm(object_to_goal, axis=-1, keepdims=True), 1e-6)
        pelvis_target = object_pos[..., :2] - (self.object_reach + PUSH_STANDOFF) * push_dir
        pelvis_reward = -config.w_pelvis_proximity * np.linalg.norm(pelvis_pos[..., :2] - pelvis_target, axis=-1).mean(-1)

        # Face the object.
        pelvis_to_object = object_pos[..., :2] - pelvis_pos[..., :2]
        heading_error = np.arctan2(pelvis_to_object[..., 1], pelvis_to_object[..., 0]) - quat_yaw(pelvis_quat)
        heading_reward = -config.w_heading * (1.0 - np.cos(heading_error)).mean(-1)

        hand_reward = np.zeros(batch_size)
        if self.use_left_arm or self.use_right_arm:
            left = np.linalg.norm(sensors[..., self.left_palm_to_object_idx], axis=-1)
            right = np.linalg.norm(sensors[..., self.right_palm_to_object_idx], axis=-1)
            hand_reward = -config.w_hand_proximity * np.minimum(left, right).mean(-1)

        velocity_reward = -config.w_object_velocity * np.square(np.linalg.norm(object_vel, axis=-1).mean(-1))
        controls_reward = -config.w_controls * np.linalg.norm(controls[..., :3], axis=-1).mean(-1)

        total = (
            fallen_reward
            + goal_reward
            + orientation_reward
            + pelvis_reward
            + heading_reward
            + hand_reward
            + velocity_reward
            + controls_reward
        )
        assert total.shape == (batch_size,)
        return total

    @property
    def reset_pose(self) -> np.ndarray:
        """Object at a random distance and direction from the goal with a random yaw; G1 behind it, facing the goal."""
        goal = np.asarray(self.config.goal_position)[:2]
        theta = np.random.uniform(-np.pi, np.pi)
        direction = np.array([np.cos(theta), np.sin(theta)])
        distance = np.random.uniform(self.radius_min, self.radius_max)
        object_xy = goal + distance * direction
        object_yaw = np.random.uniform(-np.pi, np.pi)
        object_pose = [*object_xy, 0.0, np.cos(object_yaw / 2), 0.0, 0.0, np.sin(object_yaw / 2)]

        robot_xy = object_xy + (self.object_reach + PUSH_STANDOFF + 0.1) * direction + 0.05 * np.random.randn(2)
        robot_yaw = theta + np.pi + np.random.uniform(-0.2, 0.2)
        robot_pose = [*robot_xy, STANDING_HEIGHT, np.cos(robot_yaw / 2), 0.0, 0.0, np.sin(robot_yaw / 2)]
        return np.array([*robot_pose, *DEFAULT_JOINT_POSITIONS, *object_pose])

    def success(self, model: MjModel, data: MjData, metadata: dict[str, Any] | None = None) -> bool:
        """Object at the goal position and yaw, and at rest."""
        object_pos = data.qpos[self.object_pose_idx[0:3]]
        object_vel = data.qvel[self.object_vel_idx[0:3]]
        position_check = np.linalg.norm(object_pos - self.config.goal_position, ord=np.inf) < POSITION_TOLERANCE
        yaw_diff = quat_yaw(data.qpos[self.object_pose_idx[3:7]]) - self.config.goal_yaw
        yaw_check = abs(np.arctan2(np.sin(yaw_diff), np.cos(yaw_diff))) < YAW_TOLERANCE
        velocity_check = np.linalg.norm(object_vel) < VELOCITY_TOLERANCE
        return bool(position_check and yaw_check and velocity_check)

    def failure(self, model: MjModel, data: MjData, metadata: dict[str, Any] | None = None) -> bool:
        """G1 has fallen."""
        return bool(data.qpos[self.body_pose_idx[2]] <= self.config.fall_threshold)


def _object_height(obj: G1ObjectPush) -> float:
    """Height of the top of the (scaled) object above its origin, in metres."""
    model = _scaled_object_spec(obj).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = model.body(obj.object_name).id
    geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body]
    return max(float(data.geom_xpos[g, 2] - data.xpos[body, 2] + model.geom_rbound[g]) for g in geoms)


_OBJECT_ATTRS = ("object_path", "object_name", "object_site_pos", "t_scale", "t_mass", "radius_min", "radius_max")


def make_g1_object_task(name: str, spot_task_type: type) -> type[G1ObjectPush]:
    """G1 task class pushing the same object, with the same scale, mass and start distances, as a Spot task."""
    attrs = {attr: getattr(spot_task_type, attr) for attr in _OBJECT_ATTRS}
    class_name = "G1" + "".join(part.capitalize() for part in name.removeprefix("g1_").split("_"))
    return type(class_name, (G1ObjectPush,), {"name": name, **attrs, "__module__": __name__})


__all__ = ["G1ObjectPush", "G1ObjectPushConfig", "make_g1_object_task"]
