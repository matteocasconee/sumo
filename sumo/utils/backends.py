# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Rollout and simulation backends that sumo adds on top of judo's built-in ones."""

from functools import partial

from judo.simulation.base import Simulation
from judo.utils.rollout_backend import RolloutBackend
from mujoco import MjModel

from sumo.app.dora.g1_simulation import G1Simulation
from sumo.app.dora.wbc_simulation import WbcSimulation
from sumo.tasks.alma_d2.alma_d2_base import load_alma_d2_wbc_spec
from sumo.tasks.alma_d2.alma_d2_constants import ALMA_D2_VARIANTS
from sumo.utils.mujoco import G1RolloutBackend
from sumo.wbc.rollout import WbcRolloutBackend


def make_alma_d2_rollout_backend(model: MjModel, num_threads: int, variant: str) -> RolloutBackend:
    """Alma-D2 rollouts through the variant's WBC spec (resolved exactly like the task resolves it)."""
    return WbcRolloutBackend(model, num_threads, load_alma_d2_wbc_spec(variant))


ROLLOUT_BACKEND_REGISTRY = {
    "mujoco_g1": G1RolloutBackend,
    **{f"mujoco_alma_d2_{v}": partial(make_alma_d2_rollout_backend, variant=v) for v in ALMA_D2_VARIANTS},
}

SIMULATION_BACKEND_REGISTRY: dict[str, type[Simulation]] = {
    "mujoco_g1": G1Simulation,
    "mujoco_alma_d2": WbcSimulation,
}

__all__ = ["ROLLOUT_BACKEND_REGISTRY", "SIMULATION_BACKEND_REGISTRY", "make_alma_d2_rollout_backend"]
