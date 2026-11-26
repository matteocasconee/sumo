# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Batched observation terms for WBC policies.

Every term maps a batch of MuJoCo states to a ``(B, k)`` array. Terms follow Isaac Lab conventions: base
velocities and gravity are expressed in the base frame, quaternions are ``wxyz``, and joint quantities are in
policy joint order. To support a new policy input, add a function here and register it in
``OBSERVATION_TERMS``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import mujoco
import numpy as np

from sumo.wbc.spec import WbcSpec


def quat_to_rotmat(quat: np.ndarray) -> np.ndarray:
    """Convert wxyz quaternions of shape (B, 4) to rotation matrices of shape (B, 3, 3)."""
    q = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=-1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=-1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1),
        ],
        axis=-2,
    )


def rotmat_to_quat(rot: np.ndarray) -> np.ndarray:
    """Convert rotation matrices (B, 3, 3) to wxyz quaternions (B, 4) with non-negative w."""
    out = np.empty((rot.shape[0], 4))
    for i in range(rot.shape[0]):
        mujoco.mju_mat2Quat(out[i], rot[i].reshape(9))
    out *= np.where(out[:, :1] < 0, -1.0, 1.0)
    return out


@dataclass
class ObservationContext:
    """Batched inputs available to observation terms.

    Attributes:
        qpos: Generalized positions, shape (B, nq).
        qvel: Generalized velocities, shape (B, nv).
        command: Full WBC command vector in spec order, shape (B, ncmd).
        last_action: Previous raw policy action, shape (B, njoints).
        site_xpos: World site positions (B, nsite, 3); only set when a term needs kinematics.
        site_xmat: World site orientations (B, nsite, 3, 3); only set when a term needs kinematics.
    """

    qpos: np.ndarray
    qvel: np.ndarray
    command: np.ndarray
    last_action: np.ndarray
    site_xpos: np.ndarray | None = None
    site_xmat: np.ndarray | None = None


class ObservationBuilder:
    """Builds the policy observation from batched MuJoCo states according to a WBC spec."""

    def __init__(self, spec: WbcSpec, model: mujoco.MjModel) -> None:
        self.spec = spec
        joint_ids = [model.joint(name).id for name in spec.joint_names]
        # The robot's floating base is the free joint of the root body of the policy joints (task scenes may
        # contain other free bodies, before or after the robot).
        root_body = model.body_rootid[model.jnt_bodyid[joint_ids[0]]]
        free = [
            j
            for j in range(model.njnt)
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and model.jnt_bodyid[j] == root_body
        ]
        if len(free) != 1:
            raise ValueError("WBC observations require the robot to have a floating base (free joint).")
        self.base_qpos_adr = int(model.jnt_qposadr[free[0]])
        self.base_qvel_adr = int(model.jnt_dofadr[free[0]])
        self.joint_qpos_adr = np.array([model.jnt_qposadr[j] for j in joint_ids])
        self.joint_qvel_adr = np.array([model.jnt_dofadr[j] for j in joint_ids])
        self.command_index = {name: i for i, name in enumerate(spec.command_names)}

        unknown = [t.term for t in spec.observations if t.term not in OBSERVATION_TERMS]
        if unknown:
            raise ValueError(
                f"Unknown observation terms {unknown} in {spec.source}. Supported: {sorted(OBSERVATION_TERMS)}"
            )
        self.needs_kinematics = any(t.term in KINEMATIC_TERMS for t in spec.observations)
        self.site_ids = {
            t.params["site"]: model.site(t.params["site"]).id for t in spec.observations if t.term in KINEMATIC_TERMS
        }

    def base_rotation(self, ctx: ObservationContext) -> np.ndarray:
        """World-from-base rotation matrices, shape (B, 3, 3)."""
        return quat_to_rotmat(ctx.qpos[:, self.base_qpos_adr + 3 : self.base_qpos_adr + 7])

    def build(self, ctx: ObservationContext) -> np.ndarray:
        """Concatenate all terms in spec order; returns float32 array of shape (B, obs_dim)."""
        parts = []
        for term in self.spec.observations:
            value = OBSERVATION_TERMS[term.term](self, ctx, term.params) * term.scale
            if term.clip is not None:
                value = np.clip(value, -term.clip, term.clip)
            parts.append(value)
        if not parts:
            return np.zeros((ctx.qpos.shape[0], 0), dtype=np.float32)
        return np.concatenate(parts, axis=-1).astype(np.float32)


TermFn = Callable[[ObservationBuilder, ObservationContext, dict], np.ndarray]


def base_lin_vel(b: ObservationBuilder, ctx: ObservationContext, params: dict) -> np.ndarray:
    """Base linear velocity in the base frame (MuJoCo free-joint linear velocity is in world frame)."""
    v_world = ctx.qvel[:, b.base_qvel_adr : b.base_qvel_adr + 3]
    return np.einsum("bji,bj->bi", b.base_rotation(ctx), v_world)


def base_ang_vel(b: ObservationBuilder, ctx: ObservationContext, params: dict) -> np.ndarray:
    """Base angular velocity in the base frame (MuJoCo free-joint angular velocity is already local)."""
    return ctx.qvel[:, b.base_qvel_adr + 3 : b.base_qvel_adr + 6]


def projected_gravity(b: ObservationBuilder, ctx: ObservationContext, params: dict) -> np.ndarray:
    """Unit gravity direction expressed in the base frame."""
    return -b.base_rotation(ctx)[:, 2, :]


def base_height(b: ObservationBuilder, ctx: ObservationContext, params: dict) -> np.ndarray:
    """Base height above the world origin (flat ground)."""
    return ctx.qpos[:, b.base_qpos_adr + 2 : b.base_qpos_adr + 3]


def joint_pos(b: ObservationBuilder, ctx: ObservationContext, params: dict) -> np.ndarray:
    """Absolute joint positions."""
    return ctx.qpos[:, b.joint_qpos_adr]


def joint_pos_rel(b: ObservationBuilder, ctx: ObservationContext, params: dict) -> np.ndarray:
    """Joint positions relative to the policy's default joint positions."""
    return ctx.qpos[:, b.joint_qpos_adr] - b.spec.default_joint_pos


def joint_vel(b: ObservationBuilder, ctx: ObservationContext, params: dict) -> np.ndarray:
    """Joint velocities."""
    return ctx.qvel[:, b.joint_qvel_adr]


def last_action(b: ObservationBuilder, ctx: ObservationContext, params: dict) -> np.ndarray:
    """Raw policy action from the previous policy step."""
    return ctx.last_action


def command(b: ObservationBuilder, ctx: ObservationContext, params: dict) -> np.ndarray:
    """WBC command entries; all of them in spec order, or the subset given by ``params['names']``."""
    names = params.get("names")
    if names is None:
        return ctx.command
    return ctx.command[:, [b.command_index[n] for n in names]]


def site_pos_b(b: ObservationBuilder, ctx: ObservationContext, params: dict) -> np.ndarray:
    """Position of ``params['site']`` in the base frame."""
    assert ctx.site_xpos is not None
    base_pos = ctx.qpos[:, b.base_qpos_adr : b.base_qpos_adr + 3]
    rel = ctx.site_xpos[:, b.site_ids[params["site"]]] - base_pos
    return np.einsum("bji,bj->bi", b.base_rotation(ctx), rel)


def site_quat_b(b: ObservationBuilder, ctx: ObservationContext, params: dict) -> np.ndarray:
    """Orientation (wxyz, w >= 0) of ``params['site']`` in the base frame."""
    assert ctx.site_xmat is not None
    rot_b = np.einsum("bji,bjk->bik", b.base_rotation(ctx), ctx.site_xmat[:, b.site_ids[params["site"]]])
    return rotmat_to_quat(rot_b)


OBSERVATION_TERMS: dict[str, TermFn] = {
    "base_lin_vel": base_lin_vel,
    "base_ang_vel": base_ang_vel,
    "projected_gravity": projected_gravity,
    "base_height": base_height,
    "joint_pos": joint_pos,
    "joint_pos_rel": joint_pos_rel,
    "joint_vel": joint_vel,
    "last_action": last_action,
    "command": command,
    "site_pos_b": site_pos_b,
    "site_quat_b": site_quat_b,
}
KINEMATIC_TERMS = {"site_pos_b", "site_quat_b"}
