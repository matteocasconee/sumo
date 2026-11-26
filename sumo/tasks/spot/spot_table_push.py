# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

from sumo import MODEL_PATH
from sumo.tasks.spot.spot_t_push import SpotTPush, SpotTPushConfig

# Your table URDF, used as-is.
OBJECT_PATH = str(MODEL_PATH / "xml/spot_tasks/spot_table.xml")


class SpotTablePush(SpotTPush):
    """Task getting Spot to push a 1.2 x 0.8 m table to a goal position.

    Same reward (paper Eq. 3), reset, and success check as push-T (``SpotTPush``); ``t_scale`` and ``t_mass`` scale the table.
    """

    name = "spot_table_push"
    object_path = OBJECT_PATH
    object_name = "table_link"
    object_site_pos = (0.0, 0.0, 0.75)  # centre of the table top
    t_scale = 0.7
    # The table reaches ~0.72 m from its centre, so start it clear of Spot.
    radius_min = 2.0
    radius_max = 3.0


__all__ = ["SpotTablePush", "SpotTPushConfig"]
