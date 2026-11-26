# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

from sumo import MODEL_PATH
from sumo.tasks.spot.spot_t_push import SpotTPush, SpotTPushConfig

OBJECT_PATH = str(MODEL_PATH / "xml/spot_tasks/spot_mug.xml")


class SpotMugPush(SpotTPush):
    """Task getting Spot to push a mug to a goal position.

    Same reward (paper Eq. 3), reset, and success check as push-T (``SpotTPush``); ``t_scale`` and ``t_mass`` scale the mug.
    """

    name = "spot_mug_push"
    object_path = OBJECT_PATH
    object_name = "mug"
    t_scale = 4.0
    t_mass = 1.5  # at the file's ceramic density the 6x mug would weigh ~105 kg


__all__ = ["SpotMugPush", "SpotTPushConfig"]
