# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Simulation backend that steps a task through its low-level WBC policy."""

import numpy as np
from judo.simulation.base import Simulation
from mujoco import mj_step

from sumo.wbc import WbcController


class WbcSimulation(Simulation):
    """Simulation for tasks exposing a ``wbc_spec`` (e.g. Alma-D2).

    Each ``step`` evaluates the WBC policy once and advances physics by ``task.physics_substeps`` steps, so the
    simulation timestep (``task.dt``) equals the policy period. The same ``WbcController`` code runs inside the
    MPC rollouts, which keeps the planner's model and the simulated robot consistent.
    """

    def set_task(self, task_name: str) -> None:
        super().set_task(task_name)
        spec = getattr(self.task, "wbc_spec", None)
        if spec is None:
            raise ValueError(f"Task '{task_name}' has no `wbc_spec`; use a different simulation backend.")
        self.wbc = WbcController(spec, self.task.sim_model)
        self.reset_policy_state()

    def reset_policy_state(self) -> None:
        """Set the previous action to the one that holds the current joint positions."""
        self.last_action = self.wbc.hold_action(self.task.data.qpos[None])

    def step(self, command: np.ndarray) -> None:
        if self.paused:
            return
        data = self.task.data
        wbc_command = np.asarray(self.task.task_to_sim_ctrl(command), dtype=float).reshape(1, -1)
        action = self.wbc.act(data.qpos[None], data.qvel[None], wbc_command, self.last_action, datas=[data])
        data.ctrl[:] = self.wbc.action_to_ctrl(action)[0]
        self.last_action = action

        self.task.pre_sim_step()
        for _ in range(self.wbc.physics_substeps):
            mj_step(self.task.sim_model, data)
        self.task.post_sim_step()


__all__ = ["WbcSimulation"]
