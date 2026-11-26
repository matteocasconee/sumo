# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Alma-D2 versions of sumo's Spot tasks.

Every Spot task is ported by swapping the robot inside the Spot task's own scene: the Spot body tree, its
actuators and contact excludes are removed from the Spot task XML and the Alma-D2 robot is attached in their
place. Spot's frame names are recreated as sites on the corresponding Alma-D2 frames (``SPOT_SITE_ALIASES``),
the Alma base body/free joint take Spot's names (``body``/``base``), and all Spot sensors are re-created on
those aliases. The Spot task class then runs unchanged on the Alma-D2 model: same objects, rewards, configs,
reset distributions, and success/failure checks.

Differences to the Spot versions:
    * The MPC action space is the Alma-D2 WBC command vector; Spot rewards see it converted to Spot's layout
      (base velocity commands mapped by name, the rest at Spot's defaults). A normalized WBC command cost
      (``w_wbc_command``) replaces Spot's arm-command regularization.
    * Alma-D2 has no gripper: the resistance-based grasp terms of the grasp tasks are zero. Grasp-point
      proximity/orientation terms use the tool frame (hook tip region or bare flange).
    * Physics options (timestep, solver) are Alma-D2's, so the WBC runs at its trained rate in every scene.
"""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar

import mujoco
import numpy as np

from sumo.tasks.alma_d2.alma_d2_base import AlmaD2WbcMixin, absolutize_robot_meshes
from sumo.tasks.alma_d2.alma_d2_constants import (
    FLOATING_BASE_JOINT,
    HOME_JOINT_POS,
    JOINT_NAMES,
    STANDING_HEIGHT,
    AlmaD2Variant,
)

SPOT_ROOT_BODY = "body"
SPOT_FREE_JOINT = "base"
SPOT_ROBOT_NQ = 7 + 12 + 7  # free joint, legs, arm incl. finger
SPOT_FALLEN_THRESHOLD = 0.35  # base height [m], as in the Spot tasks
MAX_RESET_ATTEMPTS = 100
ALMA_ROOT_BODY = "base"

# Spot frame -> (Alma-D2 site whose pose it takes, or body whose origin it takes; gripper-frame convention).
# Spot's gripper frame has x pointing out of the gripper; the Alma-D2 tool frame has z pointing out of the flange.
GRIPPER_FRAME_SITES = {"site_arm_link_wr1", "site_arm_link_fngr"}
SPOT_SITE_ALIASES: dict[str, tuple[str, str]] = {
    "site_body": ("body", "base"),
    "site_front_left": ("site", "LF_foot"),
    "site_front_right": ("site", "RF_foot"),
    "site_rear_left": ("site", "LH_foot"),
    "site_rear_right": ("site", "RH_foot"),
    "site_arm_link_sh0": ("body", "dynaarm_SHOULDER"),
    "site_arm_link_sh1": ("body", "dynaarm_UPPERARM"),
    "site_arm_link_el0": ("body", "dynaarm_ELBOW"),
    "site_arm_link_el1": ("body", "dynaarm_FOREARM"),
    "site_arm_link_wr0": ("body", "dynaarm_WRIST_1"),
    "site_arm_link_wr1": ("site", "tool"),
    "site_arm_link_fngr": ("site", "tool"),
}
# Columns: Spot gripper x, y, z expressed in the Alma-D2 tool frame (x_spot = z_tool, y_spot = x_tool, z_spot = y_tool).
_TOOL_TO_GRIPPER = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
BASE_VELOCITY_COMMANDS = ("base_lin_vel_x", "base_lin_vel_y", "base_ang_vel_z")

_SENSOR_FIELDS = ("type", "objtype", "objname", "reftype", "refname", "cutoff", "noise", "datatype", "needstage", "dim")


def _gripper_quat(site_quat: np.ndarray) -> np.ndarray:
    rot = np.zeros(4)
    mujoco.mju_mat2Quat(rot, _TOOL_TO_GRIPPER.flatten())
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, np.asarray(site_quat, dtype=float) / np.linalg.norm(site_quat), rot)
    return quat


def _alma_robot_spec(variant: AlmaD2Variant) -> mujoco.MjSpec:
    """Alma-D2 robot spec with Spot frame aliases, Spot's root names, and no trace sensors of its own."""
    robot = mujoco.MjSpec.from_file(str(variant.robot_xml))
    absolutize_robot_meshes(robot)
    sites = {site.name: (body, site) for body in robot.bodies for site in body.sites}
    bodies = {body.name: body for body in robot.bodies}
    for alias, (kind, target) in SPOT_SITE_ALIASES.items():
        if kind == "body":
            body, pos, quat = bodies[target], np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
        else:
            body, site = sites[target]
            pos, quat = np.array(site.pos), np.array(site.quat)
        if alias in GRIPPER_FRAME_SITES:
            quat = _gripper_quat(quat)
        body.add_site(name=alias, pos=pos, quat=quat, size=[0.01, 0.01, 0.01], group=5)
    for sensor in list(robot.sensors):
        if sensor.name.startswith("trace_"):
            robot.delete(sensor)  # the Spot scene's trace sensors cover the same frames
    return robot


def swap_spot_for_alma(spec: mujoco.MjSpec, variant: AlmaD2Variant) -> None:
    """Replace the Spot robot in a Spot task spec by Alma-D2 (in place)."""
    spot_root = spec.body(SPOT_ROOT_BODY)
    spot_bodies = {b.name for b in spot_root.find_all(mujoco.mjtObj.mjOBJ_BODY)} | {SPOT_ROOT_BODY}
    spot_meshes = {g.meshname for g in spot_root.find_all(mujoco.mjtObj.mjOBJ_GEOM) if g.meshname}

    # Sensors that reference Spot frames are deleted with them; record all sensors to re-create them in order.
    sensors = [(s.name, {f: getattr(s, f) for f in _SENSOR_FIELDS}) for s in spec.sensors]
    for sensor in list(spec.sensors):
        spec.delete(sensor)
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for exclude in list(spec.excludes):
        if exclude.bodyname1 in spot_bodies or exclude.bodyname2 in spot_bodies:
            spec.delete(exclude)
    spec.delete(spot_root)
    for mesh in list(spec.meshes):
        if mesh.name in spot_meshes:
            spec.delete(mesh)

    robot = _alma_robot_spec(variant)
    spec.option.timestep = robot.option.timestep
    spec.option.integrator = robot.option.integrator
    spec.option.cone = robot.option.cone
    spec.option.impratio = robot.option.impratio
    spec.attach(robot, frame=spec.worldbody.add_frame(), prefix="")

    # Spot names for the root body and floating base, used by the Spot task code and sensors.
    next(b for b in spec.bodies if b.name == ALMA_ROOT_BODY).name = SPOT_ROOT_BODY
    next(j for j in spec.joints if j.name == FLOATING_BASE_JOINT).name = SPOT_FREE_JOINT

    for name, fields in sensors:
        sensor = spec.add_sensor(name=name)
        for field, value in fields.items():
            setattr(sensor, field, value)


class AlmaD2SpotTask(AlmaD2WbcMixin):
    """Mixin that runs a Spot task (next base class in the MRO) on Alma-D2. See the module docstring."""

    spot_task_name: ClassVar[str]
    config: Any
    model: mujoco.MjModel
    spec: mujoco.MjSpec

    def __init__(self) -> None:
        super().__init__()  # the Spot task's __init__, on the swapped model (see _process_spec)
        self.spot_default_command = np.asarray(self.default_command, dtype=float).copy()
        self.init_wbc()
        self._command_index = {name: i for i, name in enumerate(self.wbc_spec.command_names)}
        self.reset()  # type: ignore[attr-defined]

    def _process_spec(self) -> None:
        super()._process_spec()  # type: ignore[misc]  # Spot asset resolution for the task objects
        swap_spot_for_alma(self.spec, self.variant)

    @property
    def robot_qpos_indices(self) -> np.ndarray:
        """Qpos indices of the robot: free joint (7) followed by the 18 joints in MuJoCo order."""
        base = self.model.jnt_qposadr[self.model.joint(SPOT_FREE_JOINT).id]
        joints = [self.model.jnt_qposadr[self.model.joint(name).id] for name in JOINT_NAMES]
        return np.array([*range(base, base + 7), *joints])

    @property
    def reset_pose(self) -> np.ndarray:
        """The Spot task's reset pose with the robot part replaced by Alma-D2's home pose (same x, y, yaw).

        Spot's reset distributions occasionally place the object inside the robot (Spot itself hits this in a
        few percent of resets); such samples are redrawn, up to ``MAX_RESET_ATTEMPTS`` times.
        """
        qpos = self._spot_reset_to_alma(np.asarray(super().reset_pose, dtype=float))  # type: ignore[misc]
        for _ in range(MAX_RESET_ATTEMPTS - 1):
            if not self._robot_touches_objects(qpos):
                break
            qpos = self._spot_reset_to_alma(np.asarray(super().reset_pose, dtype=float))  # type: ignore[misc]
        return qpos

    def _spot_reset_to_alma(self, spot_qpos: np.ndarray) -> np.ndarray:
        robot_idx = self.robot_qpos_indices
        if len(spot_qpos) - SPOT_ROBOT_NQ != self.model.nq - len(robot_idx):
            raise ValueError(f"Unexpected Spot reset pose size {len(spot_qpos)} for {type(self).__name__}")
        qpos = np.empty(self.model.nq)
        object_mask = np.ones(self.model.nq, dtype=bool)
        object_mask[robot_idx] = False
        qpos[object_mask] = spot_qpos[SPOT_ROBOT_NQ:]
        base_pose = spot_qpos[:7].copy()
        base_pose[2] = STANDING_HEIGHT
        qpos[robot_idx] = [*base_pose, *HOME_JOINT_POS]
        return qpos

    def _robot_touches_objects(self, qpos: np.ndarray) -> bool:
        data = mujoco.MjData(self.model)
        data.qpos[:] = qpos
        mujoco.mj_fwdPosition(self.model, data)
        robot_root = self.model.body(SPOT_ROOT_BODY).id
        is_robot = self.model.body_rootid == robot_root
        for contact in data.contact[: data.ncon]:
            b1, b2 = self.model.geom_bodyid[contact.geom1], self.model.geom_bodyid[contact.geom2]
            if b1 != 0 and b2 != 0 and is_robot[b1] != is_robot[b2]:
                return True
        return False

    def to_spot_controls(self, controls: np.ndarray) -> np.ndarray:
        """Express WBC commands in the Spot task's control layout for the Spot reward terms."""
        full = self.task_to_sim_ctrl(controls)
        spot = np.broadcast_to(self.spot_default_command, (*full.shape[:-1], len(self.spot_default_command))).copy()
        for i, name in enumerate(BASE_VELOCITY_COMMANDS):
            spot[..., i] = full[..., self._command_index[name]] if name in self._command_index else 0.0
        return spot

    def reward(
        self,
        states: np.ndarray,
        sensors: np.ndarray,
        controls: np.ndarray,
        system_metadata: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """The Spot task reward, minus a normalized WBC command cost."""
        spot_reward = super().reward(states, sensors, self.to_spot_controls(controls), system_metadata)  # type: ignore[misc]
        return spot_reward - self.config.w_wbc_command * self.command_cost(controls)

    def failure(self, model: mujoco.MjModel, data: mujoco.MjData, metadata: dict[str, Any] | None = None) -> bool:
        """The Spot task's failure check, or a fall check for Spot tasks that define none."""
        spot_failure = getattr(super(), "failure", None)
        if spot_failure is not None:
            return bool(spot_failure(model, data, metadata))
        threshold = getattr(self.config, "spot_fallen_threshold", SPOT_FALLEN_THRESHOLD)
        return bool(data.qpos[self.model.jnt_qposadr[self.model.joint(SPOT_FREE_JOINT).id] + 2] <= threshold)

    # Alma-D2 has no gripper: grasp detection (SpotResistanceGraspMixin) is disabled.
    def init_gripper_state(self) -> None:
        self.gripper_joint_idx = -1

    def grasp_state(self, qpos: np.ndarray, controls: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        no_grasp = np.zeros(qpos.shape[:-1], dtype=bool)
        return no_grasp, no_grasp.copy(), np.zeros(qpos.shape[:-1])


def alma_config_type(spot_config_type: type) -> type:
    """Spot task config extended with the WBC command cost weight."""
    return dataclasses.make_dataclass(
        f"AlmaD2{spot_config_type.__name__.removeprefix('Spot')}",
        [("w_wbc_command", float, 1.0)],
        bases=(spot_config_type,),
    )


def make_alma_spot_task(spot_task_name: str, spot_task_type: type, variant: AlmaD2Variant) -> tuple[type, type]:
    """Return (task class, config class) for the Alma-D2 ``variant`` version of a Spot task."""
    config_type = alma_config_type(spot_task_type.config_t)
    suffix = "".join(part.capitalize() for part in variant.name.split("_"))
    task_type = type(
        f"AlmaD2{spot_task_type.__name__.removeprefix('Spot')}{suffix}",
        (AlmaD2SpotTask, spot_task_type),
        {
            "variant": variant,
            "spot_task_name": spot_task_name,
            "name": f"alma_d2_{variant.name}_{spot_task_name.removeprefix('spot_')}",
            "config_t": config_type,
            "__module__": __name__,
        },
    )
    return task_type, config_type


__all__ = [
    "SPOT_SITE_ALIASES",
    "AlmaD2SpotTask",
    "alma_config_type",
    "make_alma_spot_task",
    "swap_spot_for_alma",
]
