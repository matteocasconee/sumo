# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Declarative description of a low-level whole-body controller (WBC) policy.

A WBC spec is a YAML file that describes everything sumo needs to run a learned low-level policy inside the
MPC rollouts and the simulation: the policy file, its control rate, joint order, action scaling, actuator gains,
the command interface that the MPC samples over, and the observation layout. See ``sumo/wbc/specs/`` for
examples and ``docs/alma_d2.md`` for the full contract.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

SPEC_DIR = Path(__file__).resolve().parent / "specs"
POLICY_TYPES = ("stub", "onnx")


@dataclass(frozen=True)
class CommandTerm:
    """One entry of the WBC command vector.

    Attributes:
        name: Command name. For the stub policy, a name equal to a joint name is a joint position target.
        low: Lower bound of the MPC search range.
        high: Upper bound of the MPC search range.
        default: Nominal value, used for the MPC warm start and when ``optimize`` is false.
        optimize: If false, the entry is held at ``default`` and is not part of the MPC action space.
    """

    name: str
    low: float
    high: float
    default: float = 0.0
    optimize: bool = True


@dataclass(frozen=True)
class ObservationTerm:
    """One entry of the policy observation, concatenated in spec order.

    Attributes:
        term: Name of the term in ``sumo.wbc.observations.OBSERVATION_TERMS``.
        scale: Multiplier applied to the term.
        clip: Symmetric clip applied after scaling, if set.
        params: Term-specific parameters (e.g. ``site`` for end-effector terms).
    """

    term: str
    scale: float = 1.0
    clip: float | None = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class WbcSpec:
    """Parsed WBC spec. Per-joint arrays are in policy joint order (``joint_names``)."""

    name: str
    policy_type: str
    policy_path: Path | None
    control_dt: float
    joint_names: list[str]
    default_joint_pos: np.ndarray
    action_scale: np.ndarray
    stiffness: np.ndarray | None
    damping: np.ndarray | None
    effort_limit: np.ndarray | None
    commands: list[CommandTerm]
    observations: list[ObservationTerm]
    clip_actions: float | None = None
    source: Path | None = None

    @property
    def command_names(self) -> list[str]:
        """Names of all command entries."""
        return [c.name for c in self.commands]

    @property
    def command_defaults(self) -> np.ndarray:
        """Default value of every command entry."""
        return np.array([c.default for c in self.commands], dtype=float)

    @property
    def optimized_command_indices(self) -> np.ndarray:
        """Indices of the command entries exposed to the MPC."""
        return np.array([i for i, c in enumerate(self.commands) if c.optimize], dtype=int)

    @property
    def num_joints(self) -> int:
        """Number of joints driven by the policy."""
        return len(self.joint_names)

    def physics_substeps(self, model: mujoco.MjModel) -> int:
        """Number of physics steps per policy step for ``model``."""
        ratio = self.control_dt / model.opt.timestep
        substeps = round(ratio)
        if substeps < 1 or abs(ratio - substeps) > 1e-6:
            raise ValueError(
                f"WBC control_dt={self.control_dt} must be an integer multiple of the model timestep "
                f"{model.opt.timestep} (spec {self.source})."
            )
        return substeps

    def validate(self, model: mujoco.MjModel) -> None:
        """Check the spec against a MuJoCo model; raises ``ValueError`` with every problem found."""
        problems = []
        for name in self.joint_names:
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) < 0:
                problems.append(f"joint '{name}' is not in the model")
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) < 0:
                problems.append(f"no actuator named '{name}' (actuators must be named after their joint)")
        for c in self.commands:
            if not c.low <= c.default <= c.high:
                problems.append(f"command '{c.name}': default {c.default} outside [{c.low}, {c.high}]")
        if len(set(self.command_names)) != len(self.commands):
            problems.append("command names must be unique")
        if self.policy_type == "onnx" and (self.policy_path is None or not self.policy_path.exists()):
            problems.append(f"ONNX policy not found at {self.policy_path}")
        try:
            self.physics_substeps(model)
        except ValueError as exc:
            problems.append(str(exc))
        if problems:
            raise ValueError(f"Invalid WBC spec {self.source}:\n  - " + "\n  - ".join(problems))


def _per_joint(value: Any, joint_names: list[str], key: str) -> np.ndarray:
    """Resolve a scalar, a list in joint order, or a {regex: value} mapping (Isaac Lab style) to an array."""
    if isinstance(value, (int, float)):
        return np.full(len(joint_names), float(value))
    if isinstance(value, list):
        if len(value) != len(joint_names):
            raise ValueError(f"'{key}' has {len(value)} entries, expected {len(joint_names)}")
        return np.asarray(value, dtype=float)
    if isinstance(value, dict):
        out = np.full(len(joint_names), np.nan)
        for pattern, v in value.items():
            matched = [i for i, name in enumerate(joint_names) if re.fullmatch(pattern, name)]
            if not matched:
                raise ValueError(f"'{key}': pattern '{pattern}' matches no joint")
            out[matched] = float(v)
        missing = [name for name, v in zip(joint_names, out, strict=True) if np.isnan(v)]
        if missing:
            raise ValueError(f"'{key}' has no value for joints {missing}")
        return out
    raise ValueError(f"'{key}' must be a number, a list, or a mapping, got {type(value).__name__}")


def load_wbc_spec(path: str | Path) -> WbcSpec:
    """Load and parse a WBC spec YAML file."""
    path = Path(path).expanduser().resolve()
    raw = yaml.safe_load(path.read_text())

    policy = raw.get("policy", {})
    policy_type = policy.get("type", "onnx")
    if policy_type not in POLICY_TYPES:
        raise ValueError(f"{path}: policy.type must be one of {POLICY_TYPES}, got '{policy_type}'")
    policy_path = policy.get("path")
    if policy_path is not None:
        policy_path = Path(os.path.expandvars(policy_path)).expanduser()
        if not policy_path.is_absolute():
            policy_path = path.parent / policy_path

    joint_names = list(raw["joint_names"])
    actuators = raw.get("actuators", {})
    return WbcSpec(
        name=raw.get("name", path.stem),
        policy_type=policy_type,
        policy_path=policy_path,
        control_dt=float(raw["control_dt"]),
        joint_names=joint_names,
        default_joint_pos=_per_joint(raw["default_joint_pos"], joint_names, "default_joint_pos"),
        action_scale=_per_joint(raw.get("action_scale", 1.0), joint_names, "action_scale"),
        stiffness=_per_joint(actuators["stiffness"], joint_names, "stiffness") if "stiffness" in actuators else None,
        damping=_per_joint(actuators["damping"], joint_names, "damping") if "damping" in actuators else None,
        effort_limit=(
            _per_joint(actuators["effort_limit"], joint_names, "effort_limit") if "effort_limit" in actuators else None
        ),
        commands=[CommandTerm(**c) for c in raw["commands"]],
        observations=[ObservationTerm(**o) for o in raw.get("observations") or []],
        clip_actions=raw.get("clip_actions"),
        source=path,
    )


def resolve_spec_path(env_var: str, default_name: str) -> Path:
    """Return the spec path from ``env_var`` if set, otherwise the packaged spec ``default_name``."""
    override = os.environ.get(env_var)
    return Path(override).expanduser().resolve() if override else SPEC_DIR / default_name


def apply_actuator_gains(model: mujoco.MjModel, spec: WbcSpec) -> None:
    """Write the spec's PD gains and effort limits into the model's position actuators (in place)."""
    for i, name in enumerate(spec.joint_names):
        act = model.actuator(name).id
        if spec.stiffness is not None:
            model.actuator_gainprm[act, 0] = spec.stiffness[i]
            model.actuator_biasprm[act, 1] = -spec.stiffness[i]
        if spec.damping is not None:
            model.actuator_biasprm[act, 2] = -spec.damping[i]
        if spec.effort_limit is not None:
            model.actuator_forcelimited[act] = 1
            model.actuator_forcerange[act] = [-spec.effort_limit[i], spec.effort_limit[i]]
