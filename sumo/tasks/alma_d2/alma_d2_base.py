# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Generic, TypeVar

import mujoco
import numpy as np
from judo.tasks.base import Task, TaskConfig
from mujoco import MjData, MjModel

from sumo.tasks.alma_d2.alma_d2_constants import (
    ALMA_D2_MESH_DIR,
    ALMA_D2_VARIANTS,
    FLOATING_BASE_JOINT,
    HOME_QPOS,
    AlmaD2Variant,
)
from sumo.utils.indexing import get_pos_indices, get_sensor_indices
from sumo.wbc import WbcSpec, apply_actuator_gains, load_wbc_spec, resolve_spec_path

ALMA_D2_WBC_SPEC_ENV = "SUMO_ALMA_D2_WBC_SPEC"
ALMA_D2_DEFAULT_WBC_SPEC = "alma_d2_stub.yaml"


def wbc_spec_env_var(variant: str) -> str:
    """Variant-specific spec override, e.g. ``SUMO_ALMA_D2_NO_HOOK_WBC_SPEC``."""
    return f"SUMO_ALMA_D2_{variant.upper()}_WBC_SPEC"


def load_alma_d2_wbc_spec(variant: str) -> WbcSpec:
    """Load the WBC spec for a variant.

    Resolution order: ``$SUMO_ALMA_D2_<VARIANT>_WBC_SPEC``, then ``$SUMO_ALMA_D2_WBC_SPEC``, then the packaged
    stub spec.
    """
    env_var = wbc_spec_env_var(variant) if os.environ.get(wbc_spec_env_var(variant)) else ALMA_D2_WBC_SPEC_ENV
    return load_wbc_spec(resolve_spec_path(env_var, ALMA_D2_DEFAULT_WBC_SPEC))


@dataclass
class AlmaD2BaseConfig(TaskConfig):
    """Base config for Alma-D2 tasks."""

    fall_penalty: float = 2500.0
    fall_height: float = 0.35
    w_controls: float = 0.1


ConfigT = TypeVar("ConfigT", bound=AlmaD2BaseConfig)


def absolutize_robot_meshes(spec: mujoco.MjSpec) -> None:
    """Point Alma-D2 meshes at absolute paths.

    Spot scenes with the robot swapped in live in other directories, where MuJoCo would resolve the robot's
    relative mesh paths against the wrong directory; absolute paths also keep the Viser mesh lookup
    (``modelfiledir / meshdir / file``) correct.
    """
    for mesh in spec.meshes:
        robot_mesh = ALMA_D2_MESH_DIR / Path(mesh.file).name
        if robot_mesh.exists():
            mesh.file = str(robot_mesh)


class AlmaD2WbcMixin:
    """WBC plumbing shared by every Alma-D2 task: command space, gains, and control-rate settings.

    The MPC action space is the WBC command vector described by the WBC spec (only the entries with
    ``optimize: true``). ``task_to_sim_ctrl`` fills in the remaining entries with their defaults, and the
    ``mujoco_alma_d2_<variant>`` rollout / ``mujoco_alma_d2`` simulation backends turn full commands into joint
    targets with the policy. Call ``init_wbc`` once the model is compiled.
    """

    # Robot variant; registered tasks are per-variant subclasses (see ``for_variant``).
    variant: ClassVar[AlmaD2Variant] = ALMA_D2_VARIANTS["hook"]
    model: MjModel
    sim_model: MjModel
    wbc_spec: WbcSpec
    default_command: np.ndarray

    @classmethod
    def for_variant(cls, variant: AlmaD2Variant) -> type:
        """Subclass of this task bound to ``variant`` (task registration needs a no-argument constructor)."""
        suffix = "".join(part.capitalize() for part in variant.name.split("_"))
        return type(f"{cls.__name__}{suffix}", (cls,), {"variant": variant, "__module__": cls.__module__})

    def init_wbc(self, wbc_spec: WbcSpec | None = None) -> None:
        """Load the WBC spec, apply its actuator gains, and set up the command space."""
        self.wbc_spec = wbc_spec if wbc_spec is not None else load_alma_d2_wbc_spec(self.variant.name)
        self.wbc_spec.validate(self.model)
        apply_actuator_gains(self.model, self.wbc_spec)
        if self.sim_model is not self.model:
            apply_actuator_gains(self.sim_model, self.wbc_spec)
        self._optimized_idx = self.wbc_spec.optimized_command_indices
        self.default_command = self.wbc_spec.command_defaults[self._optimized_idx]

    @property
    def physics_substeps(self) -> int:
        """Physics steps per MPC control step: one WBC policy step."""
        return self.wbc_spec.physics_substeps(self.model)

    @property
    def uses_locomotion_policy(self) -> bool:
        """Alma-D2 tasks always run through a low-level policy."""
        return True

    @property
    def nu(self) -> int:
        """Number of optimized WBC command entries."""
        return len(self._optimized_idx)

    @property
    def actuator_ctrlrange(self) -> np.ndarray:
        """MPC search bounds of the optimized command entries, shape (nu, 2)."""
        commands = [self.wbc_spec.commands[i] for i in self._optimized_idx]
        return np.array([[c.low, c.high] for c in commands])

    def optimizer_warm_start(self) -> np.ndarray:
        """Warm start the optimizer at the nominal command."""
        return self.default_command.copy()

    def get_action_components(self) -> list[str]:
        """Names of the optimized command entries."""
        return [f"alma_d2/{self.wbc_spec.commands[i].name}" for i in self._optimized_idx]

    def task_to_sim_ctrl(self, controls: np.ndarray) -> np.ndarray:
        """Expand optimized controls (..., nu) to full WBC commands (..., ncmd)."""
        controls = np.asarray(controls)
        full = np.broadcast_to(self.wbc_spec.command_defaults, (*controls.shape[:-1], len(self.wbc_spec.commands)))
        full = full.copy()
        full[..., self._optimized_idx] = controls
        return full

    def command_cost(self, controls: np.ndarray) -> np.ndarray:
        """Mean squared command deviation from nominal, normalized by the search range; shape (batch,)."""
        span = self.actuator_ctrlrange[:, 1] - self.actuator_ctrlrange[:, 0]
        normalized = (controls - self.default_command) / span
        return np.square(normalized).sum(axis=-1).mean(axis=-1)


class AlmaD2Base(AlmaD2WbcMixin, Task[ConfigT], Generic[ConfigT]):
    """Base class for Alma-D2 tasks with Alma-specific scenes (see ``alma_d2_spot`` for the Spot task ports)."""

    config_t: type[AlmaD2BaseConfig] = AlmaD2BaseConfig  # type: ignore[assignment]

    def __init__(self, model_path: str | Path | None = None, wbc_spec: WbcSpec | None = None) -> None:
        super().__init__(model_path if model_path is not None else self.variant.scene_xml)
        self.init_wbc(wbc_spec)
        self.body_pose_idx = get_pos_indices(self.model, FLOATING_BASE_JOINT)
        self.tool_pos_idx = get_sensor_indices(self.model, "trace_tool")
        self.reset()

    def _process_spec(self) -> None:
        absolutize_robot_meshes(self.spec)

    def fall_reward(self, states: np.ndarray) -> np.ndarray:
        """``-fall_penalty`` for rollouts where the base drops below ``fall_height``; shape (batch,)."""
        base_height = states[..., self.body_pose_idx[2]]
        fallen = (base_height < self.config.fall_height).any(axis=-1)
        return np.where(fallen, -self.config.fall_penalty, 0.0)

    def reward(
        self,
        states: np.ndarray,
        sensors: np.ndarray,
        controls: np.ndarray,
        system_metadata: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Stand still: fall penalty plus a small command cost."""
        return self.fall_reward(states) - self.config.w_controls * self.command_cost(controls)

    @property
    def reset_pose(self) -> np.ndarray:
        """Robot qpos in the home pose; subclasses append object poses."""
        return HOME_QPOS.copy()

    def reset(self) -> None:
        """Reset the robot (and objects) to the reset pose at rest."""
        self.data.qpos[:] = self.reset_pose
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def failure(self, model: MjModel, data: MjData, metadata: dict[str, Any] | None = None) -> bool:
        """The robot has fallen."""
        return bool(data.qpos[self.body_pose_idx[2]] < self.config.fall_height)


__all__ = [
    "ALMA_D2_WBC_SPEC_ENV",
    "AlmaD2Base",
    "AlmaD2BaseConfig",
    "AlmaD2WbcMixin",
    "absolutize_robot_meshes",
    "load_alma_d2_wbc_spec",
    "wbc_spec_env_var",
]
