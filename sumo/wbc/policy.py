# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Low-level WBC policy evaluation shared by the MPC rollouts and the simulation."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import Sequence

import mujoco
import numpy as np

from sumo.wbc.observations import ObservationBuilder, ObservationContext
from sumo.wbc.spec import WbcSpec


class PolicyModel(ABC):
    """Maps a batch of observations (and the raw command) to raw policy actions of shape (B, njoints)."""

    @abstractmethod
    def __call__(self, obs: np.ndarray, command: np.ndarray) -> np.ndarray:
        """Evaluate the policy."""


class StubPolicyModel(PolicyModel):
    """Placeholder until the learned WBC is available.

    Legs hold the default stance; any command entry named after a joint is used as that joint's position target.
    Base velocity commands are ignored, so the robot does not walk.
    """

    def __init__(self, spec: WbcSpec) -> None:
        self.spec = spec
        cmd_index = {name: i for i, name in enumerate(spec.command_names)}
        self.joint_cmd = [(j, cmd_index[name]) for j, name in enumerate(spec.joint_names) if name in cmd_index]
        ignored = [name for name in spec.command_names if name not in spec.joint_names]
        if ignored:
            warnings.warn(
                f"Stub WBC '{spec.name}' ignores commands {ignored}; the robot will not walk until a learned "
                "WBC spec is configured.",
                stacklevel=2,
            )

    def __call__(self, obs: np.ndarray, command: np.ndarray) -> np.ndarray:
        targets = np.broadcast_to(self.spec.default_joint_pos, (command.shape[0], self.spec.num_joints)).copy()
        for j, c in self.joint_cmd:
            targets[:, j] = command[:, c]
        return (targets - self.spec.default_joint_pos) / self.spec.action_scale


class OnnxPolicyModel(PolicyModel):
    """ONNX policy evaluated with onnxruntime; supports fixed (1) and dynamic batch dimensions."""

    def __init__(self, spec: WbcSpec, obs_dim: int) -> None:
        import onnxruntime as ort

        assert spec.policy_path is not None
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(spec.policy_path), options, providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1:
            raise ValueError(
                f"{spec.policy_path}: expected a single observation input, got {[i.name for i in inputs]}. "
                "Recurrent policies need their hidden state wired in explicitly."
            )
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        batch_dim, in_dim = inputs[0].shape[0], inputs[0].shape[-1]
        out_dim = outputs[0].shape[-1]
        if isinstance(in_dim, int) and in_dim != obs_dim:
            raise ValueError(f"{spec.policy_path}: policy expects {in_dim} observations, spec builds {obs_dim}.")
        if isinstance(out_dim, int) and out_dim != spec.num_joints:
            raise ValueError(
                f"{spec.policy_path}: policy outputs {out_dim} actions, spec has {spec.num_joints} joints."
            )
        self.fixed_batch = isinstance(batch_dim, int)
        if self.fixed_batch and batch_dim != 1:
            raise ValueError(f"{spec.policy_path}: unsupported fixed batch size {batch_dim}.")

    def __call__(self, obs: np.ndarray, command: np.ndarray) -> np.ndarray:
        if not self.fixed_batch:
            return np.asarray(self.session.run([self.output_name], {self.input_name: obs})[0], dtype=np.float64)
        # Exported with batch size 1: evaluate row by row. Re-export with a dynamic batch axis for speed.
        rows = [np.asarray(self.session.run([self.output_name], {self.input_name: o[None]})[0]) for o in obs]
        return np.concatenate(rows).astype(np.float64)


class WbcController:
    """Runs a WBC spec on batched MuJoCo states and converts policy actions to actuator controls."""

    def __init__(self, spec: WbcSpec, model: mujoco.MjModel) -> None:
        spec.validate(model)
        self.spec = spec
        self.model = model
        self.physics_substeps = spec.physics_substeps(model)
        self.obs_builder = ObservationBuilder(spec, model)
        self.actuator_ids = np.array([model.actuator(name).id for name in spec.joint_names])
        if len(set(self.actuator_ids)) != model.nu:
            raise ValueError(f"WBC spec {spec.source} must drive every actuator of the model (nu={model.nu}).")
        obs_dim = self.obs_builder.build(self._dummy_context()).shape[-1]
        self.obs_dim = obs_dim
        self.policy: PolicyModel = (
            StubPolicyModel(spec) if spec.policy_type == "stub" else OnnxPolicyModel(spec, obs_dim)
        )

    def _dummy_context(self) -> ObservationContext:
        nsite = self.model.nsite
        return ObservationContext(
            qpos=self.model.qpos0[None].copy(),
            qvel=np.zeros((1, self.model.nv)),
            command=self.spec.command_defaults[None],
            last_action=np.zeros((1, self.spec.num_joints)),
            site_xpos=np.zeros((1, nsite, 3)),
            site_xmat=np.tile(np.eye(3), (1, nsite, 1, 1)),
        )

    def hold_action(self, qpos: np.ndarray) -> np.ndarray:
        """Action that keeps the joints where they are; used as ``last_action`` at the start of a rollout."""
        q = qpos[:, self.obs_builder.joint_qpos_adr]
        return (q - self.spec.default_joint_pos) / self.spec.action_scale

    def act(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        command: np.ndarray,
        last_action: np.ndarray,
        datas: Sequence[mujoco.MjData] | None = None,
    ) -> np.ndarray:
        """Evaluate the policy for a batch of states; returns raw actions of shape (B, njoints).

        Args:
            qpos: Positions, shape (B, nq).
            qvel: Velocities, shape (B, nv).
            command: Full command vectors in spec order, shape (B, ncmd).
            last_action: Previous raw actions, shape (B, njoints).
            datas: One MjData per batch entry; only needed when an observation term uses kinematics.
        """
        ctx = ObservationContext(qpos=qpos, qvel=qvel, command=command, last_action=last_action)
        if self.obs_builder.needs_kinematics:
            if datas is None:
                raise ValueError("This WBC spec has kinematic observation terms; pass `datas`.")
            ctx.site_xpos, ctx.site_xmat = self._site_poses(qpos, qvel, datas)
        obs = self.obs_builder.build(ctx)
        action = self.policy(obs, command)
        if self.spec.clip_actions is not None:
            action = np.clip(action, -self.spec.clip_actions, self.spec.clip_actions)
        return action

    def _site_poses(
        self, qpos: np.ndarray, qvel: np.ndarray, datas: Sequence[mujoco.MjData]
    ) -> tuple[np.ndarray, np.ndarray]:
        xpos = np.empty((qpos.shape[0], self.model.nsite, 3))
        xmat = np.empty((qpos.shape[0], self.model.nsite, 3, 3))
        for i, d in enumerate(datas):
            d.qpos[:] = qpos[i]
            d.qvel[:] = qvel[i]
            mujoco.mj_kinematics(self.model, d)
            xpos[i] = d.site_xpos
            xmat[i] = d.site_xmat.reshape(-1, 3, 3)
        return xpos, xmat

    def action_to_ctrl(self, action: np.ndarray) -> np.ndarray:
        """Convert raw actions (B, njoints) to position targets in actuator order (B, nu)."""
        ctrl = np.empty((action.shape[0], self.model.nu))
        ctrl[:, self.actuator_ids] = self.spec.default_joint_pos + self.spec.action_scale * action
        return ctrl
