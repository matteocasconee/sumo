# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Rollout backend that runs a WBC spec inside the MPC rollouts."""

from __future__ import annotations

import mujoco
import numpy as np
from judo.utils.mj_rollout_backend import make_model_data_pairs
from judo.utils.rollout_backend import RolloutBackend
from mujoco.rollout import Rollout

from sumo.wbc.policy import WbcController
from sumo.wbc.spec import WbcSpec

_FULL_STATE = mujoco.mjtState.mjSTATE_FULLPHYSICS


class WbcRolloutBackend(RolloutBackend):
    """Parallel rollouts with a low-level WBC policy in the loop.

    Each control step evaluates the policy once for the whole batch (one batched ONNX call) and then advances
    physics by ``physics_substeps`` steps with ``mujoco.rollout``'s thread pool. Controls passed to
    :meth:`rollout` are full WBC command vectors (``task.task_to_sim_ctrl`` output), one per control step.
    """

    def __init__(self, model: mujoco.MjModel, num_threads: int, spec: WbcSpec) -> None:
        self.model = model
        self.spec = spec
        self.wbc = WbcController(spec, model)
        self.physics_substeps = self.wbc.physics_substeps
        self.num_threads = num_threads
        self._setup(num_threads)

        template = mujoco.MjData(model)
        self._state_template = np.empty(mujoco.mj_stateSize(model, _FULL_STATE))
        mujoco.mj_getState(model, template, self._state_template, _FULL_STATE)

    def _setup(self, num_threads: int) -> None:
        self._models, self._datas = make_model_data_pairs(self.model, num_threads)
        self._rollout = Rollout(nthread=num_threads)

    def rollout(
        self,
        x0: np.ndarray,
        controls: np.ndarray,
        last_policy_output: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, None]:
        """Roll out WBC commands.

        Args:
            x0: Initial state (nq+nv,) or batched (B, nq+nv).
            controls: WBC commands, shape (B, T, ncmd).
            last_policy_output: Unused; the previous action is initialized to hold the current joint positions.

        Returns:
            states (B, T, nq+nv) and sensors (B, T, nsensordata) after each control step, and None.
        """
        nq, nv = self.model.nq, self.model.nv
        num_rollouts, horizon = controls.shape[0], controls.shape[1]
        if num_rollouts != self.num_threads:
            raise ValueError(f"Expected {self.num_threads} rollouts, got {num_rollouts}.")
        if x0.ndim == 1:
            x0 = np.tile(x0, (num_rollouts, 1))

        full_state = np.tile(self._state_template, (num_rollouts, 1))
        full_state[:, 0] = 0.0  # time
        full_state[:, 1 : 1 + nq + nv] = x0

        states = np.empty((num_rollouts, horizon, nq + nv))
        sensors = np.empty((num_rollouts, horizon, self.model.nsensordata))
        last_action = self.wbc.hold_action(x0[:, :nq])
        for t in range(horizon):
            qpos = full_state[:, 1 : 1 + nq]
            qvel = full_state[:, 1 + nq : 1 + nq + nv]
            action = self.wbc.act(qpos, qvel, controls[:, t], last_action, datas=self._datas)
            ctrl = np.repeat(self.wbc.action_to_ctrl(action)[:, None], self.physics_substeps, axis=1)
            step_states, step_sensors = self._rollout.rollout(self._models, self._datas, full_state, ctrl)
            full_state = np.asarray(step_states)[:, -1]
            states[:, t] = full_state[:, 1 : 1 + nq + nv]
            sensors[:, t] = np.asarray(step_sensors)[:, -1]
            last_action = action
        return states, sensors, None

    def update(self, num_threads: int) -> None:
        """Resize the thread pool and model/data copies."""
        self.num_threads = num_threads
        self._rollout.close()
        self._setup(num_threads)
