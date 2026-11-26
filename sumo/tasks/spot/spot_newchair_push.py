# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

from sumo import MODEL_PATH
from sumo.tasks.spot.spot_t_push import SpotTPush, SpotTPushConfig

OBJECT_PATH = str(MODEL_PATH / "xml/spot_tasks/spot_newchair.xml")


class SpotNewchairPush(SpotTPush):
    """Task getting Spot to push a 0.3 x 0.3 m chair with a backrest to a goal position.

    Same reward (paper Eq. 3), reset, and success check as push-T (``SpotTPush``); ``t_scale`` and ``t_mass`` scale the chair.
    """

    name = "spot_newchair_push"
    object_path = OBJECT_PATH
    object_name = "newchair"
    object_site_pos = (0.0, 0.0, 0.40)  # centre of the seat
    t_scale = 1.0
    t_mass = 7.5
    # The 0.8 m backrest reaches Spot's body height; starting 1-2 m away overlaps Spot in ~1% of resets.
    radius_min = 1.5
    radius_max = 2.5


__all__ = ["SpotNewchairPush", "SpotTPushConfig"]
