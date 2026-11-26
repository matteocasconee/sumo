# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

from dora_utils.node import on_event
from judo.app.dora.simulation_node import SimulationNode as JudoSimulationNode

import sumo.tasks  # noqa: F401 -- register all sumo tasks
from sumo.app.dora.g1_simulation import G1Simulation
from sumo.utils.backends import SIMULATION_BACKEND_REGISTRY


class SimulationNode(JudoSimulationNode):
    """Simulation node with sumo's simulation backends registered (G1, Alma-D2)."""

    def __init__(self, init_task: str = "spot_box_push", **kwargs) -> None:
        kwargs.setdefault("backend_registry", SIMULATION_BACKEND_REGISTRY)
        super().__init__(init_task=init_task, **kwargs)

    @on_event("INPUT", "task_reset")
    def reset_task(self, event: dict) -> None:
        """Resets the task and any low-level policy state kept by the simulation."""
        super().reset_task(event)
        reset_policy_state = getattr(self.sim, "reset_policy_state", None)
        if reset_policy_state is not None:
            reset_policy_state()


__all__ = ["G1Simulation", "SimulationNode"]
