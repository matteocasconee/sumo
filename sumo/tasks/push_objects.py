# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Loading pushed objects from their own MJCF/URDF files, shared by the Spot and G1 object-push tasks."""

from __future__ import annotations

from typing import Protocol

import mujoco
import numpy as np


class PushObject(Protocol):
    """The object settings an object-push task class defines."""

    object_path: str  # MJCF or URDF file, used as-is
    object_name: str  # name of the object's body in that file; its free joint is "<object_name>_joint"
    object_site_pos: tuple[float, float, float] | None  # where to add "site_object" if the file has none
    t_scale: float  # geometry scale
    t_mass: float | None  # total mass in kg (None: the mass from the file)


def quat_yaw(quat: np.ndarray) -> np.ndarray:
    """Yaw angle of (w, x, y, z) quaternions along the last axis."""
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_tilt(quat: np.ndarray) -> np.ndarray:
    """Angle between the body z axis and world z of (w, x, y, z) quaternions along the last axis, in radians."""
    x, y = quat[..., 1], quat[..., 2]
    norm2 = np.sum(np.square(quat), axis=-1)
    return np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y) / norm2, -1.0, 1.0))


def _scale_inertia(body: mujoco.MjsBody, factor: float) -> None:
    """Scale an explicit body inertia, given as diaginertia (MJCF) or fullinertia (MJCF, URDF)."""
    if np.isnan(body.fullinertia[0]):
        body.inertia = np.asarray(body.inertia) * factor
    else:
        body.fullinertia = np.asarray(body.fullinertia) * factor


def _scaled_object_spec(obj: PushObject) -> mujoco.MjSpec:
    """The object file as a spec, with a free joint, a ``site_object`` site, and geometry scaled by ``t_scale``."""
    spec = mujoco.MjSpec.from_file(obj.object_path)
    body = spec.body(obj.object_name)
    if body is None:
        raise ValueError(f"No body named {obj.object_name!r} in {obj.object_path}")

    # URDF links come in fixed to the world: give the object a free joint so it can be pushed.
    if not any(joint.parent.name == obj.object_name for joint in spec.joints):
        body.add_freejoint(name=f"{obj.object_name}_joint")
    if not any(site.name == "site_object" for site in body.sites):
        if obj.object_site_pos is None:
            raise ValueError(f"{obj.object_path} has no 'site_object' site; set object_site_pos on the task")
        body.add_site(name="site_object", pos=obj.object_site_pos, size=[0.01, 0.01, 0.01])

    s = obj.t_scale
    for geom in body.geoms:
        geom.size = np.asarray(geom.size) * s
        geom.pos = np.asarray(geom.pos) * s
    for site in body.sites:
        site.pos = np.asarray(site.pos) * s
    if body.explicitinertial:
        # Inertia scales with length^2 at fixed mass; geom-based inertia follows the scaled geoms by itself.
        _scale_inertia(body, s**2)
        body.ipos = np.asarray(body.ipos) * s
    return spec


def load_push_object(obj: PushObject) -> mujoco.MjSpec:
    """The object as a spec ready to attach to a scene, with ``t_scale`` and ``t_mass`` applied."""
    spec = _scaled_object_spec(obj)
    body = spec.body(obj.object_name)
    if obj.t_mass is not None:
        if body.explicitinertial:
            _scale_inertia(body, obj.t_mass / body.mass)
            body.mass = obj.t_mass
        else:
            # Mass and inertia come from the geoms (mass= or density=): scale them all by one factor.
            factor = obj.t_mass / _scaled_object_spec(obj).compile().body(obj.object_name).mass[0]
            for geom in body.geoms:
                geom.density *= factor
                if not np.isnan(geom.mass):
                    geom.mass *= factor
    return spec


def object_footprint_radius(obj: PushObject) -> float:
    """Largest horizontal distance of the (scaled) object's collision geoms from its origin, in metres."""
    model = _scaled_object_spec(obj).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = model.body(obj.object_name).id
    reach = 0.0
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == body:
            offset = data.geom_xpos[g, :2] - data.xpos[body, :2]  # files may place the body away from the origin
            reach = max(reach, float(np.linalg.norm(offset)) + float(model.geom_rbound[g]))
    return reach


__all__ = ["PushObject", "load_push_object", "object_footprint_radius", "quat_tilt", "quat_yaw"]
