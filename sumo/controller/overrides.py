# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

from judo.config import set_config_overrides
from judo.controller.controller import ControllerConfig

from sumo.tasks import ALMA_D2_TASK_NAMES, G1_OBJECT_TASK_NAMES, SPOT_TASK_NAMES


def set_default_g1_box_overrides() -> None:
    """Sets the default task-specific controller config overrides for the g1 box task."""
    set_config_overrides(
        "g1_box",
        ControllerConfig,
        {
            "horizon": 2.5,
            "spline_order": "cubic",
        },
    )


def set_default_g1_door_overrides() -> None:
    """Sets the default task-specific controller config overrides for the g1 door task."""
    set_config_overrides(
        "g1_door",
        ControllerConfig,
        {
            "horizon": 2.5,
            "spline_order": "cubic",
        },
    )


def set_default_g1_chair_push_overrides() -> None:
    """Sets the default task-specific controller config overrides for the g1 chair push task."""
    set_config_overrides(
        "g1_chair_push",
        ControllerConfig,
        {
            "horizon": 2.5,
            "spline_order": "cubic",
        },
    )


def set_default_g1_table_push_overrides() -> None:
    """Sets the default task-specific controller config overrides for the g1 table push task."""
    set_config_overrides(
        "g1_table_push",
        ControllerConfig,
        {
            "horizon": 2.5,
            "spline_order": "cubic",
        },
    )


def set_default_g1_object_push_overrides() -> None:
    """Sets the default task-specific controller config overrides for the G1 object-push tasks."""
    for task_name in G1_OBJECT_TASK_NAMES:
        set_config_overrides(
            task_name,
            ControllerConfig,
            {
                "horizon": 2.5,
                "spline_order": "cubic",
            },
        )


def set_default_spot_overrides() -> None:
    """Sets the default task-specific controller config overrides for all Spot tasks."""
    for task_name in SPOT_TASK_NAMES:
        set_config_overrides(
            task_name,
            ControllerConfig,
            {
                "horizon": 2.0,
            },
        )


def set_default_alma_d2_overrides() -> None:
    """Sets the default task-specific controller config overrides for all Alma-D2 tasks."""
    for task_name in ALMA_D2_TASK_NAMES:
        set_config_overrides(
            task_name,
            ControllerConfig,
            {
                "horizon": 2.0,
                "spline_order": "cubic",
            },
        )
