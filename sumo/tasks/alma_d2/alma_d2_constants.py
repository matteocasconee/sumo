# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Robot constants for Alma-D2 (ANYmal-D + DynaArm2) and its end-effector variants."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sumo import MODEL_PATH

ALMA_D2_XML_DIR = MODEL_PATH / "xml" / "alma_d2"
ALMA_D2_MESH_DIR = MODEL_PATH / "meshes" / "alma_d2"


@dataclass(frozen=True)
class AlmaD2Variant:
    """One end-effector configuration of Alma-D2.

    Attributes:
        name: Variant name, used in task names (``alma_d2_<name>_<task>``) and generated file names.
        urdf: Source URDF in ``rsl_assets/Alma-D2/urdf``.
        has_hook: Whether the hook link is mounted on the wrist flange.
    """

    name: str
    urdf: str
    has_hook: bool

    @property
    def robot_xml(self) -> Path:
        """Generated robot MJCF."""
        return ALMA_D2_XML_DIR / f"alma_d2_{self.name}.xml"

    @property
    def scene_xml(self) -> Path:
        """Generated scene (robot on flat ground)."""
        return ALMA_D2_XML_DIR / f"scene_{self.name}.xml"


# The no-hook URDF must be identical to the hook URDF apart from the `hook` link and its joint;
# scripts/build_alma_d2_mjcf.py enforces this.
ALMA_D2_VARIANTS = {
    v.name: v
    for v in (
        AlmaD2Variant(name="hook", urdf="alma_hook.urdf", has_hook=True),
        AlmaD2Variant(name="no_hook", urdf="alma_no_hook.urdf", has_hook=False),
    )
}
HOOK_LINK = "hook"
HOOK_JOINT = "joint_hook"

FLOATING_BASE_JOINT = "floating_base"

LEG_NAMES = ("LF", "RF", "LH", "RH")
LEG_JOINT_NAMES = [f"{leg}_{joint}" for leg in LEG_NAMES for joint in ("HAA", "HFE", "KFE")]
ARM_JOINT_NAMES = ["SH_ROT", "SH_FLE", "EL_FLE", "FA_ROT", "WRIST_1", "WRIST_2"]
# MuJoCo qpos/actuator order (URDF tree order).
JOINT_NAMES = LEG_JOINT_NAMES + ARM_JOINT_NAMES

# Nominal stance, same convention as Isaac Lab's ANYMAL_D init state.
LEG_HOME_POS = {
    "HAA": 0.0,
    "F_HFE": 0.4,
    "H_HFE": -0.4,
    "F_KFE": -0.8,
    "H_KFE": 0.8,
}
# Arm "ready" pose: tool point ~0.65 m in front of the base at ~0.95 m height, flange pointing forward.
ARM_HOME_POS = {"SH_ROT": 0.0, "SH_FLE": 0.0, "EL_FLE": 2.6, "FA_ROT": 0.0, "WRIST_1": -1.05, "WRIST_2": 0.0}

# Base height at which the feet touch the ground in the home pose (both variants, < 1 mm clearance).
STANDING_HEIGHT = 0.5885


def home_joint_positions() -> dict[str, float]:
    """Nominal joint configuration keyed by joint name."""
    q = {}
    for leg in LEG_NAMES:
        front_or_hind = "F" if leg[1] == "F" else "H"
        q[f"{leg}_HAA"] = LEG_HOME_POS["HAA"]
        q[f"{leg}_HFE"] = LEG_HOME_POS[f"{front_or_hind}_HFE"]
        q[f"{leg}_KFE"] = LEG_HOME_POS[f"{front_or_hind}_KFE"]
    q.update(ARM_HOME_POS)
    return q


HOME_JOINT_POS = np.array([home_joint_positions()[name] for name in JOINT_NAMES])
# qpos of the robot in its home pose: base position (3), base quaternion wxyz (4), joints (18).
HOME_QPOS = np.concatenate([[0.0, 0.0, STANDING_HEIGHT, 1.0, 0.0, 0.0, 0.0], HOME_JOINT_POS])
