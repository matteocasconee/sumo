# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Controller with sumo rollout backend support (G1, Alma-D2)."""

from __future__ import annotations

from judo.controller.controller import Controller, ControllerConfig, make_spline
from judo.controller.controller import make_controller as _judo_make_controller
from omegaconf import DictConfig

from sumo.utils.backends import ROLLOUT_BACKEND_REGISTRY


def make_controller(
    init_task: str,
    init_optimizer: str,
    task_registration_cfg: DictConfig | None = None,
    optimizer_registration_cfg: DictConfig | None = None,
) -> Controller:
    """Make a controller with sumo's rollout backends registered."""
    return _judo_make_controller(
        init_task=init_task,
        init_optimizer=init_optimizer,
        task_registration_cfg=task_registration_cfg,
        optimizer_registration_cfg=optimizer_registration_cfg,
        rollout_backend_registry=ROLLOUT_BACKEND_REGISTRY,
    )


__all__ = ["Controller", "ControllerConfig", "make_controller", "make_spline"]
