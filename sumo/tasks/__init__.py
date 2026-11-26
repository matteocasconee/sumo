# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

from judo.tasks import TaskRegistration, get_registered_tasks, register_task
from judo.tasks.spot.spot_constants import SPOT_LOCOMOTION_POLICY_PATH

G1_TASK_NAMES = (
    "g1_base",
    "g1_box",
    "g1_chair_push",
    "g1_door",
    "g1_table_push",
)

from sumo.tasks.g1.g1_base import G1Base, G1BaseConfig
from sumo.tasks.g1.g1_box import G1Box, G1BoxConfig
from sumo.tasks.g1.g1_chair_push import G1ChairPush, G1ChairPushConfig
from sumo.tasks.g1.g1_door import G1Door, G1DoorConfig
from sumo.tasks.g1.g1_table_push import G1TablePush, G1TablePushConfig

register_task("g1_base", G1Base, G1BaseConfig, rollout_backend="mujoco_g1", simulation_backend="mujoco_g1")
register_task("g1_box", G1Box, G1BoxConfig, rollout_backend="mujoco_g1", simulation_backend="mujoco_g1")
register_task(
    "g1_chair_push",
    G1ChairPush,
    G1ChairPushConfig,
    rollout_backend="mujoco_g1",
    simulation_backend="mujoco_g1",
)
register_task("g1_door", G1Door, G1DoorConfig, rollout_backend="mujoco_g1", simulation_backend="mujoco_g1")
register_task(
    "g1_table_push",
    G1TablePush,
    G1TablePushConfig,
    rollout_backend="mujoco_g1",
    simulation_backend="mujoco_g1",
)

SPOT_TASK_NAMES = (
    "spot_base",
    "spot_box_push",
    "spot_chair_push",
    "spot_cone_push",
    "spot_rack_push",
    "spot_tire_push",
    "spot_box_upright",
    "spot_chair_upright",
    "spot_cone_upright",
    "spot_rack_upright",
    "spot_tire_upright",
    "spot_chair_ramp",
    "spot_barrier_upright",
    "spot_barrier_drag",
    "spot_tire_roll",
    "spot_tire_stack",
    "spot_tire_rack_drag",
    "spot_rugged_box_push",
    "spot_t_push",
    "spot_t_push_large",
    "spot_table_push",
    "spot_newchair_push",
    "spot_u_push",
    "spot_mug_push",
)

# Spot tasks (advanced, using C++ ONNX rollout backend via judo-rai's mujoco_spot)
from sumo.tasks.spot.spot_barrier_drag import SpotBarrierDrag, SpotBarrierDragConfig
from sumo.tasks.spot.spot_barrier_upright import SpotBarrierUpright, SpotBarrierUprightConfig
from sumo.tasks.spot.spot_base import SpotBase, SpotBaseConfig
from sumo.tasks.spot.spot_box_push import SpotBoxPush, SpotBoxPushConfig
from sumo.tasks.spot.spot_box_upright import SpotBoxUpright, SpotBoxUprightConfig
from sumo.tasks.spot.spot_chair_push import SpotChairPush, SpotChairPushConfig
from sumo.tasks.spot.spot_chair_ramp import SpotChairRamp, SpotChairRampConfig
from sumo.tasks.spot.spot_chair_upright import SpotChairUpright, SpotChairUprightConfig
from sumo.tasks.spot.spot_cone_push import SpotConePush, SpotConePushConfig
from sumo.tasks.spot.spot_cone_upright import SpotConeUpright, SpotConeUprightConfig
from sumo.tasks.spot.spot_rack_push import SpotRackPush, SpotRackPushConfig
from sumo.tasks.spot.spot_rack_upright import SpotRackUpright, SpotRackUprightConfig
from sumo.tasks.spot.spot_rugged_box_push import SpotRuggedBoxPush, SpotRuggedBoxPushConfig
from sumo.tasks.spot.spot_t_push import SpotTPush, SpotTPushConfig, SpotTPushLarge
from sumo.tasks.spot.spot_table_push import SpotTablePush
from sumo.tasks.spot.spot_newchair_push import SpotNewchairPush
from sumo.tasks.spot.spot_u_push import SpotUPush
from sumo.tasks.spot.spot_mug_push import SpotMugPush
from sumo.tasks.spot.spot_tire_push import SpotTirePush, SpotTirePushConfig
from sumo.tasks.spot.spot_tire_rack_drag import SpotTireRackDrag, SpotTireRackDragConfig
from sumo.tasks.spot.spot_tire_roll import SpotTireRoll, SpotTireRollConfig
from sumo.tasks.spot.spot_tire_stack import SpotTireStack, SpotTireStackConfig
from sumo.tasks.spot.spot_tire_upright import SpotTireUpright, SpotTireUprightConfig

_SPOT_REGISTRATION_KWARGS = {
    "rollout_backend": "mujoco_hierarchical",
    "simulation_backend": "mujoco_hierarchical",
    "locomotion_policy_path": str(SPOT_LOCOMOTION_POLICY_PATH),
}

register_task("spot_base", SpotBase, SpotBaseConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_box_push", SpotBoxPush, SpotBoxPushConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_chair_push", SpotChairPush, SpotChairPushConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_cone_push", SpotConePush, SpotConePushConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_rack_push", SpotRackPush, SpotRackPushConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_tire_push", SpotTirePush, SpotTirePushConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_box_upright", SpotBoxUpright, SpotBoxUprightConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_chair_upright", SpotChairUpright, SpotChairUprightConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_cone_upright", SpotConeUpright, SpotConeUprightConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_rack_upright", SpotRackUpright, SpotRackUprightConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_tire_upright", SpotTireUpright, SpotTireUprightConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_chair_ramp", SpotChairRamp, SpotChairRampConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_barrier_upright", SpotBarrierUpright, SpotBarrierUprightConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_barrier_drag", SpotBarrierDrag, SpotBarrierDragConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_tire_roll", SpotTireRoll, SpotTireRollConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_tire_stack", SpotTireStack, SpotTireStackConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_tire_rack_drag", SpotTireRackDrag, SpotTireRackDragConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_rugged_box_push", SpotRuggedBoxPush, SpotRuggedBoxPushConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_t_push", SpotTPush, SpotTPushConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_t_push_large", SpotTPushLarge, SpotTPushConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_table_push", SpotTablePush, SpotTPushConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_newchair_push", SpotNewchairPush, SpotTPushConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_u_push", SpotUPush, SpotTPushConfig, **_SPOT_REGISTRATION_KWARGS)
register_task("spot_mug_push", SpotMugPush, SpotTPushConfig, **_SPOT_REGISTRATION_KWARGS)

# G1 versions of the Spot object-push tasks: same object file, scale, mass and start distances as the Spot task
# (sumo/tasks/g1/g1_object_push.py). g1_newtable_push is named so to stay apart from the existing g1_table_push.
from sumo.tasks.g1.g1_object_push import G1ObjectPushConfig, make_g1_object_task

G1_OBJECT_TASKS = {
    "g1_t_push": "spot_t_push",
    "g1_t_push_large": "spot_t_push_large",
    "g1_newtable_push": "spot_table_push",
    "g1_newchair_push": "spot_newchair_push",
    "g1_u_push": "spot_u_push",
    "g1_mug_push": "spot_mug_push",
}
G1_OBJECT_TASK_NAMES = tuple(G1_OBJECT_TASKS)
for _g1_name, _spot_name in G1_OBJECT_TASKS.items():
    register_task(
        _g1_name,
        make_g1_object_task(_g1_name, get_registered_tasks()[_spot_name].task_type),
        G1ObjectPushConfig,
        rollout_backend="mujoco_g1",
        simulation_backend="mujoco_g1",
    )

# Alma-D2 tasks, registered once per robot variant as `alma_d2_<variant>_<task>` (e.g. alma_d2_hook_tire_push,
# alma_d2_no_hook_tire_push): every Spot task above except spot_base is ported by swapping the robot in the Spot
# scene (sumo/tasks/alma_d2/alma_d2_spot.py); `base` (the spot_base counterpart) and `reach` are Alma-D2 scenes.
# Rollouts run the low-level WBC chosen by $SUMO_ALMA_D2_<VARIANT>_WBC_SPEC / $SUMO_ALMA_D2_WBC_SPEC (default: stub).
from sumo.tasks.alma_d2.alma_d2_base import AlmaD2Base, AlmaD2BaseConfig
from sumo.tasks.alma_d2.alma_d2_constants import ALMA_D2_VARIANTS
from sumo.tasks.alma_d2.alma_d2_reach import AlmaD2Reach, AlmaD2ReachConfig
from sumo.tasks.alma_d2.alma_d2_spot import make_alma_spot_task

ALMA_D2_NATIVE_TASKS = {
    "base": (AlmaD2Base, AlmaD2BaseConfig),
    "reach": (AlmaD2Reach, AlmaD2ReachConfig),
}
ALMA_D2_SPOT_TASKS = {name.removeprefix("spot_"): name for name in SPOT_TASK_NAMES if name != "spot_base"}
ALMA_D2_TASK_SUFFIXES = (*ALMA_D2_NATIVE_TASKS, *ALMA_D2_SPOT_TASKS)
ALMA_D2_TASK_NAMES = tuple(f"alma_d2_{v}_{suffix}" for v in ALMA_D2_VARIANTS for suffix in ALMA_D2_TASK_SUFFIXES)

for _variant in ALMA_D2_VARIANTS.values():
    _backends = {"rollout_backend": f"mujoco_alma_d2_{_variant.name}", "simulation_backend": "mujoco_alma_d2"}
    for _suffix, (_task_cls, _config_cls) in ALMA_D2_NATIVE_TASKS.items():
        register_task(f"alma_d2_{_variant.name}_{_suffix}", _task_cls.for_variant(_variant), _config_cls, **_backends)
    for _suffix, _spot_name in ALMA_D2_SPOT_TASKS.items():
        _task_cls, _config_cls = make_alma_spot_task(_spot_name, get_registered_tasks()[_spot_name].task_type, _variant)
        register_task(f"alma_d2_{_variant.name}_{_suffix}", _task_cls, _config_cls, **_backends)

SUMO_TASK_NAMES = G1_TASK_NAMES + G1_OBJECT_TASK_NAMES + SPOT_TASK_NAMES + ALMA_D2_TASK_NAMES


def get_sumo_registered_tasks() -> dict[str, TaskRegistration]:
    """Return only the task registrations owned by sumo."""
    registered_tasks = get_registered_tasks()
    return {task_name: registered_tasks[task_name] for task_name in SUMO_TASK_NAMES if task_name in registered_tasks}
