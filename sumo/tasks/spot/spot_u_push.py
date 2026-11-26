# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

from sumo import MODEL_PATH
from sumo.tasks.spot.spot_t_push import SpotTPush, SpotTPushConfig

OBJECT_PATH = str(MODEL_PATH / "xml/spot_tasks/spot_u_shape.xml")


class SpotUPush(SpotTPush):
    """Task getting Spot to push a U-shaped block to a goal position.

    Same reward (paper Eq. 3), reset, and success check as push-T (``SpotTPush``); ``t_scale`` and ``t_mass`` scale the U.
    """

    name = "spot_u_push"
    object_path = OBJECT_PATH
    object_name = "u_shape"
    t_scale = 2.0
    # The 0.4 m wide U overlaps Spot in ~0.6% of resets at the default 1-2 m start distance.
    radius_min = 1.25
    radius_max = 2.25


__all__ = ["SpotUPush", "SpotTPushConfig"]
