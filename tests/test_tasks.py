from dataclasses import fields

import mujoco

import numpy as np
import pytest
from judo.tasks import get_registered_tasks
from mujoco import mj_forward

from sumo.tasks.g1.g1_base import G1Base, G1BaseConfig
from sumo.tasks.g1.g1_box import G1Box, G1BoxConfig
from sumo.tasks.g1.g1_chair_push import G1ChairPush, G1ChairPushConfig
from sumo.tasks.g1.g1_door import G1Door, G1DoorConfig
from sumo.tasks.g1.g1_table_push import G1TablePush, G1TablePushConfig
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
from sumo.tasks.push_objects import quat_yaw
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
from sumo.tasks.spot.spot_upright import ground_clearance_height

G1_TASK_CONFIGS = [
    (G1Base, G1BaseConfig, 3),
    (G1Box, G1BoxConfig, 3),
    (G1ChairPush, G1ChairPushConfig, 3),
    (G1Door, G1DoorConfig, 7),
    (G1TablePush, G1TablePushConfig, 11),
]

SPOT_TASK_CONFIGS = [
    (SpotBase, SpotBaseConfig),
    (SpotBoxPush, SpotBoxPushConfig),
    (SpotChairPush, SpotChairPushConfig),
    (SpotConePush, SpotConePushConfig),
    (SpotRackPush, SpotRackPushConfig),
    (SpotTirePush, SpotTirePushConfig),
    (SpotBoxUpright, SpotBoxUprightConfig),
    (SpotChairUpright, SpotChairUprightConfig),
    (SpotConeUpright, SpotConeUprightConfig),
    (SpotRackUpright, SpotRackUprightConfig),
    (SpotTireUpright, SpotTireUprightConfig),
    (SpotChairRamp, SpotChairRampConfig),
    (SpotBarrierUpright, SpotBarrierUprightConfig),
    (SpotBarrierDrag, SpotBarrierDragConfig),
    (SpotTireRoll, SpotTireRollConfig),
    (SpotTireStack, SpotTireStackConfig),
    (SpotTireRackDrag, SpotTireRackDragConfig),
    (SpotRuggedBoxPush, SpotRuggedBoxPushConfig),
    (SpotTPush, SpotTPushConfig),
    (SpotTPushLarge, SpotTPushConfig),
    (SpotTablePush, SpotTPushConfig),
    (SpotNewchairPush, SpotTPushConfig),
    (SpotUPush, SpotTPushConfig),
    (SpotMugPush, SpotTPushConfig),
]

SIMPLIFIED_SPOT_PUSH_TASK_CONFIGS = [
    (SpotBoxPush, SpotBoxPushConfig),
    (SpotChairPush, SpotChairPushConfig),
    (SpotConePush, SpotConePushConfig),
    (SpotRackPush, SpotRackPushConfig),
    (SpotTirePush, SpotTirePushConfig),
    (SpotTPush, SpotTPushConfig),
    (SpotTPushLarge, SpotTPushConfig),
    (SpotTablePush, SpotTPushConfig),
    (SpotNewchairPush, SpotTPushConfig),
    (SpotUPush, SpotTPushConfig),
    (SpotMugPush, SpotTPushConfig),
]

SIMPLIFIED_SPOT_UPRIGHT_TASK_CONFIGS = [
    (SpotBoxUpright, SpotBoxUprightConfig, "box_body", "z"),
    (SpotChairUpright, SpotChairUprightConfig, "yellow_chair", "z"),
    (SpotConeUpright, SpotConeUprightConfig, "traffic_cone", "z"),
    (SpotRackUpright, SpotRackUprightConfig, "tire_rack", "z"),
    (SpotTireUpright, SpotTireUprightConfig, "tire", "horizontal"),
]

REGISTERED_SPOT_TASK_NAMES = [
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
]


def _make_g1_rollout_inputs(task, seed: int = 0):
    rng = np.random.default_rng(seed)
    batch_size = 4
    horizon = 10
    states = rng.standard_normal((batch_size, horizon + 1, task.model.nq + task.model.nv))
    sensors = rng.standard_normal((batch_size, horizon, task.model.nsensordata))
    controls = rng.standard_normal((batch_size, horizon, task.nu))
    return states, sensors, controls


def _make_spot_rollout_inputs(task, seed: int = 0):
    rng = np.random.default_rng(seed)
    batch_size = 4
    horizon = 10
    states = rng.standard_normal((batch_size, horizon, task.model.nq + task.model.nv))
    sensors = rng.standard_normal((batch_size, horizon, task.model.nsensordata))
    controls = rng.standard_normal((batch_size, horizon, task.nu))
    return states, sensors, controls


@pytest.mark.parametrize(
    "task_cls,config_cls,expected_nu",
    G1_TASK_CONFIGS,
    ids=lambda x: x.__name__ if hasattr(x, "__name__") else str(x),
)
def test_g1_task_instantiation(task_cls, config_cls, expected_nu):
    task = task_cls()
    assert task.model is not None
    assert task.nu == expected_nu
    assert task.config_t is config_cls
    assert isinstance(task.config, config_cls)


@pytest.mark.parametrize(
    "task_cls,config_cls,expected_nu",
    G1_TASK_CONFIGS,
    ids=lambda x: x.__name__ if hasattr(x, "__name__") else str(x),
)
def test_g1_task_reset(task_cls, config_cls, expected_nu):
    task = task_cls()
    task.reset()
    np.testing.assert_array_equal(task.data.qpos, task.reset_pose)
    np.testing.assert_array_equal(task.data.qvel, np.zeros(task.model.nv))


@pytest.mark.parametrize(
    "task_cls,config_cls,expected_nu",
    G1_TASK_CONFIGS,
    ids=lambda x: x.__name__ if hasattr(x, "__name__") else str(x),
)
def test_g1_task_to_sim_ctrl(task_cls, config_cls, expected_nu):
    task = task_cls()
    controls = np.zeros(expected_nu)
    result = task.task_to_sim_ctrl(controls)
    assert result.shape == (17,)


@pytest.mark.parametrize(
    "task_cls,config_cls,expected_nu",
    G1_TASK_CONFIGS,
    ids=lambda x: x.__name__ if hasattr(x, "__name__") else str(x),
)
def test_g1_task_reward_shape(task_cls, config_cls, expected_nu):
    task = task_cls()
    states, sensors, controls = _make_g1_rollout_inputs(task)
    reward = task.reward(states, sensors, controls)
    assert reward.shape == (states.shape[0],)


@pytest.mark.parametrize(
    "task_cls,config_cls,expected_nu",
    G1_TASK_CONFIGS,
    ids=lambda x: x.__name__ if hasattr(x, "__name__") else str(x),
)
def test_g1_task_pre_rollout(task_cls, config_cls, expected_nu):
    task = task_cls()
    task.reset()
    curr_state = np.concatenate([task.data.qpos, task.data.qvel])
    task.pre_rollout(curr_state)


@pytest.mark.parametrize(
    "task_cls,config_cls,expected_nu",
    G1_TASK_CONFIGS,
    ids=lambda x: x.__name__ if hasattr(x, "__name__") else str(x),
)
def test_g1_task_ctrlrange(task_cls, config_cls, expected_nu):
    task = task_cls()
    ctrlrange = task.ctrlrange
    assert ctrlrange.shape == (expected_nu, 2)
    assert np.all(ctrlrange[:, 0] <= ctrlrange[:, 1])


@pytest.mark.parametrize(
    "task_cls,config_cls,expected_nu",
    G1_TASK_CONFIGS,
    ids=lambda x: x.__name__ if hasattr(x, "__name__") else str(x),
)
def test_g1_task_actuator_ctrlrange(task_cls, config_cls, expected_nu):
    task = task_cls()
    ctrlrange = task.actuator_ctrlrange
    assert ctrlrange.shape == (expected_nu, 2)
    assert np.all(ctrlrange[:, 0] <= ctrlrange[:, 1])


@pytest.mark.parametrize(
    "task_cls,config_cls",
    SPOT_TASK_CONFIGS,
    ids=lambda x: x.__name__ if hasattr(x, "__name__") else str(x),
)
def test_spot_task_instantiation(task_cls, config_cls):
    task = task_cls()
    assert task.model is not None
    assert task.nu > 0


@pytest.mark.parametrize(
    "task_cls,config_cls",
    SPOT_TASK_CONFIGS,
    ids=lambda x: x.__name__ if hasattr(x, "__name__") else str(x),
)
def test_spot_task_reset(task_cls, config_cls):
    task = task_cls()
    task.reset()
    assert len(task.data.qpos) == task.model.nq
    np.testing.assert_array_equal(task.data.qvel, np.zeros(task.model.nv))


@pytest.mark.parametrize(
    "task_cls,config_cls",
    SPOT_TASK_CONFIGS,
    ids=lambda x: x.__name__ if hasattr(x, "__name__") else str(x),
)
def test_spot_task_to_sim_ctrl(task_cls, config_cls):
    task = task_cls()
    result = task.task_to_sim_ctrl(np.zeros(task.nu))
    assert result.shape[-1] == 25


@pytest.mark.parametrize(
    "task_cls,config_cls",
    SPOT_TASK_CONFIGS,
    ids=lambda x: x.__name__ if hasattr(x, "__name__") else str(x),
)
def test_spot_task_reward_shape(task_cls, config_cls):
    task = task_cls()
    states, sensors, controls = _make_spot_rollout_inputs(task)
    reward = task.reward(states, sensors, controls)
    assert reward.shape == (states.shape[0],)


def _get_task_attr(task, *names: str) -> int:
    for name in names:
        if hasattr(task, name):
            return getattr(task, name)
    raise AttributeError(f"{type(task).__name__} has none of {names}")


def _gripper_distance(task, sensors: np.ndarray, object_pos: np.ndarray) -> np.ndarray:
    if hasattr(task, "gripper_pos_idx"):
        gripper_pos_idx = task.gripper_pos_idx
        gripper_pos = sensors[..., gripper_pos_idx : gripper_pos_idx + 3]
        return np.linalg.norm(gripper_pos - object_pos, axis=-1)

    end_effector_to_object_start = _get_task_attr(
        task,
        "end_effector_to_object_idx",
        "end_effector_to_object_start",
    )
    end_effector_to_object = sensors[..., end_effector_to_object_start : end_effector_to_object_start + 3]
    return np.linalg.norm(end_effector_to_object, axis=-1)


@pytest.mark.parametrize(
    "task_cls,config_cls",
    SIMPLIFIED_SPOT_PUSH_TASK_CONFIGS,
    ids=lambda x: x.__name__ if hasattr(x, "__name__") else str(x),
)
def test_simplified_spot_push_reward_uses_analysis_terms(task_cls, config_cls):
    task = task_cls()
    states, sensors, controls = _make_spot_rollout_inputs(task)

    qpos = states[..., : task.model.nq]
    object_pose_idx = _get_task_attr(task, "object_pose_idx", "object_pose_start")
    object_vel_idx = _get_task_attr(task, "object_vel_idx", "object_vel_start")
    object_pos = qpos[..., object_pose_idx : object_pose_idx + 3]
    object_linear_velocity = states[..., object_vel_idx : object_vel_idx + 3]

    expected = -task.config.w_goal * np.linalg.norm(
        object_pos - np.asarray(task.config.goal_position)[None, None], axis=-1
    ).mean(-1)
    expected += -task.config.w_gripper_proximity * _gripper_distance(task, sensors, object_pos).mean(-1)
    expected += -task.config.w_object_velocity * np.square(np.linalg.norm(object_linear_velocity, axis=-1).mean(-1))

    np.testing.assert_allclose(task.reward(states, sensors, controls), expected)
    np.testing.assert_allclose(task.reward(states, sensors, controls + 100.0), expected)


@pytest.mark.parametrize(
    "task_cls,config_cls",
    SIMPLIFIED_SPOT_PUSH_TASK_CONFIGS,
    ids=lambda x: x.__name__ if hasattr(x, "__name__") else str(x),
)
def test_simplified_spot_push_configs_only_expose_analysis_terms(task_cls, config_cls):
    config_fields = {field.name: field for field in fields(config_cls)}
    assert set(config_fields) == {
        "goal_position",
        "w_goal",
        "w_gripper_proximity",
        "w_object_velocity",
    }
    assert config_fields["w_goal"].type is float
    assert config_fields["w_gripper_proximity"].type is float
    assert config_fields["w_object_velocity"].type is float
    assert config_fields["goal_position"].type is np.ndarray


@pytest.mark.parametrize(
    "task_cls,config_cls,body_name,orientation_kind",
    SIMPLIFIED_SPOT_UPRIGHT_TASK_CONFIGS,
    ids=lambda x: x.__name__ if hasattr(x, "__name__") else str(x),
)
def test_simplified_spot_upright_reward_uses_analysis_terms(task_cls, config_cls, body_name, orientation_kind):
    task = task_cls()
    states, sensors, controls = _make_spot_rollout_inputs(task)

    qpos = states[..., : task.model.nq]
    object_pose_idx = _get_task_attr(task, "object_pose_idx", "object_pose_start")
    object_pos = qpos[..., object_pose_idx : object_pose_idx + 3]
    gripper_distance = _gripper_distance(task, sensors, object_pos)

    if orientation_kind == "horizontal":
        axis_idx = _get_task_attr(task, "object_y_axis_idx", "tire_y_axis_idx")
        object_axis = sensors[..., axis_idx : axis_idx + 3]
        orientation_error = np.abs(object_axis[..., 2])
    else:
        axis_idx = task.object_z_axis_idx
        object_axis = sensors[..., axis_idx : axis_idx + 3]
        orientation_error = 1.0 - object_axis[..., 2]

    expected = -task.config.w_orientation * orientation_error.mean(axis=-1)
    expected += -task.config.w_gripper_proximity * gripper_distance.mean(axis=-1)

    np.testing.assert_allclose(task.reward(states, sensors, controls), expected)
    np.testing.assert_allclose(task.reward(states, sensors, controls + 100.0), expected)


@pytest.mark.parametrize(
    "task_cls,config_cls,body_name,orientation_kind",
    SIMPLIFIED_SPOT_UPRIGHT_TASK_CONFIGS,
    ids=lambda x: x.__name__ if hasattr(x, "__name__") else str(x),
)
def test_simplified_spot_upright_configs_only_expose_analysis_terms(
    task_cls,
    config_cls,
    body_name,
    orientation_kind,
):
    config_fields = {field.name: field for field in fields(config_cls)}
    assert set(config_fields) == {
        "w_orientation",
        "w_gripper_proximity",
    }
    assert config_fields["w_orientation"].type is float
    assert config_fields["w_gripper_proximity"].type is float


@pytest.mark.parametrize(
    "task_cls,config_cls,body_name,orientation_kind",
    SIMPLIFIED_SPOT_UPRIGHT_TASK_CONFIGS,
    ids=lambda x: x.__name__ if hasattr(x, "__name__") else str(x),
)
def test_simplified_spot_upright_reset_randomizes_attitude_without_ground_penetration(
    task_cls,
    config_cls,
    body_name,
    orientation_kind,
):
    task = task_cls()
    object_pose_idx = _get_task_attr(task, "object_pose_idx", "object_pose_start")

    np.random.seed(0)
    reset_pose_a = task.reset_pose
    np.random.seed(1)
    reset_pose_b = task.reset_pose

    quat_a = reset_pose_a[object_pose_idx + 3 : object_pose_idx + 7]
    quat_b = reset_pose_b[object_pose_idx + 3 : object_pose_idx + 7]
    z_a = reset_pose_a[object_pose_idx + 2]

    np.testing.assert_allclose(np.linalg.norm(quat_a), 1.0)
    assert not np.allclose(quat_a, quat_b)
    assert z_a >= ground_clearance_height(task.model, body_name, quat_a)


@pytest.mark.parametrize(
    "task_cls,config_cls,body_name,orientation_kind",
    SIMPLIFIED_SPOT_UPRIGHT_TASK_CONFIGS,
    ids=lambda x: x.__name__ if hasattr(x, "__name__") else str(x),
)
def test_simplified_spot_upright_reset_rejects_already_successful_orientation(
    task_cls,
    config_cls,
    body_name,
    orientation_kind,
    monkeypatch,
):
    task = task_cls()
    object_pose_idx = _get_task_attr(task, "object_pose_idx", "object_pose_start")
    already_successful_quat = np.array([1.0, 0.0, 0.0, 0.0])
    fallen_quat = np.array([np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0])
    quat_samples = iter([already_successful_quat, fallen_quat])

    monkeypatch.setattr("sumo.tasks.spot.spot_upright.random_unit_quat", lambda: next(quat_samples))

    reset_pose = task.reset_pose

    np.testing.assert_allclose(reset_pose[object_pose_idx + 3 : object_pose_idx + 7], fallen_quat)
    task.data.qpos[:] = reset_pose
    task.data.qvel[:] = 0.0
    mj_forward(task.model, task.data)
    assert not task.success(task.model, task.data)


@pytest.mark.parametrize(
    "task_cls,config_cls",
    SPOT_TASK_CONFIGS,
    ids=lambda x: x.__name__ if hasattr(x, "__name__") else str(x),
)
def test_spot_task_ctrlrange(task_cls, config_cls):
    task = task_cls()
    ctrlrange = task.actuator_ctrlrange
    assert ctrlrange.shape == (task.nu, 2)
    assert np.all(ctrlrange[:, 0] <= ctrlrange[:, 1])


@pytest.mark.parametrize("task_name", REGISTERED_SPOT_TASK_NAMES)
def test_registered_spot_task_instantiation(task_name):
    registration = get_registered_tasks()[task_name]
    task = registration.task_type()
    assert task.model is not None
    assert isinstance(task.config, registration.task_config_type)


@pytest.mark.g1_extensions
def test_g1_controller_uses_g1_backend():
    from sumo.controller import make_controller
    from sumo.utils.mujoco import G1RolloutBackend

    controller = make_controller("g1_box", "cem")

    assert isinstance(controller.rollout_backend, G1RolloutBackend)
    assert controller.action_normalizer.dim == controller.task.nu


def test_t_push_large_scales_geometry_and_sets_mass():
    small, large = SpotTPush().model, SpotTPushLarge().model
    small_body, large_body = small.body("t_shape").id, large.body("t_shape").id
    scale = SpotTPushLarge.t_scale
    for name in ("t_shape_top_bar", "t_shape_stem"):
        np.testing.assert_allclose(large.geom(name).size, scale * small.geom(name).size)
        np.testing.assert_allclose(large.geom(name).pos, scale * small.geom(name).pos)
    np.testing.assert_allclose(large.body_ipos[large_body], scale * small.body_ipos[small_body])
    assert large.body_mass[large_body] == pytest.approx(SpotTPushLarge.t_mass)
    mass_ratio = SpotTPushLarge.t_mass / small.body_mass[small_body]
    np.testing.assert_allclose(large.body_inertia[large_body], small.body_inertia[small_body] * mass_ratio * scale**2)


def test_newchair_resets_never_overlap_spot():
    task = SpotNewchairPush()
    model = task.model
    np.random.seed(0)
    for _ in range(100):
        task.reset()
        for contact in task.data.contact[: task.data.ncon]:
            b1, b2 = model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2]
            assert b1 == 0 or b2 == 0 or model.body_rootid[b1] == model.body_rootid[b2]


OBJECT_PUSH_TASKS = [SpotTPush, SpotTPushLarge, SpotTablePush, SpotNewchairPush, SpotUPush, SpotMugPush]


@pytest.mark.parametrize("task_cls", OBJECT_PUSH_TASKS)
def test_object_push_uses_object_file_geometry(task_cls):
    """The pushed object is the one in object_path (scaled by t_scale), not a copy."""
    model = task_cls().model
    spec = mujoco.MjSpec.from_file(task_cls.object_path)
    if not any(joint.parent.name == task_cls.object_name for joint in spec.joints):
        spec.body(task_cls.object_name).add_freejoint()  # URDF links are fixed to the world otherwise
    source = spec.compile()
    body, source_body = model.body(task_cls.object_name).id, source.body(task_cls.object_name).id

    sizes = sorted(model.geom_size[g].tolist() for g in range(model.ngeom) if model.geom_bodyid[g] == body)
    expected = sorted(
        (task_cls.t_scale * source.geom_size[g]).tolist() for g in range(source.ngeom) if source.geom_bodyid[g] == source_body
    )
    np.testing.assert_allclose(sizes, expected)
    expected_mass = task_cls.t_mass if task_cls.t_mass is not None else source.body_mass[source_body]
    assert model.body_mass[body] == pytest.approx(expected_mass)


@pytest.mark.parametrize("task_cls", OBJECT_PUSH_TASKS)
def test_object_push_inertia_follows_scale_and_mass(task_cls):
    """Scaling lengths by s and the mass to m scales the inertia by (m / m_file) * s^2, for every way a file can define it."""

    class Unscaled(task_cls):
        t_scale = 1.0
        t_mass = None

    model, base = task_cls().model, Unscaled().model
    body, base_body = model.body(task_cls.object_name).id, base.body(task_cls.object_name).id
    mass_ratio = model.body_mass[body] / base.body_mass[base_body]
    np.testing.assert_allclose(
        model.body_inertia[body], base.body_inertia[base_body] * mass_ratio * task_cls.t_scale**2, rtol=1e-6
    )
    np.testing.assert_allclose(model.body_ipos[body], base.body_ipos[base_body] * task_cls.t_scale, atol=1e-9)


@pytest.mark.parametrize("task_cls", [SpotTPush, SpotTPushLarge, SpotTablePush, SpotNewchairPush, SpotUPush, SpotMugPush])
def test_object_push_modified_reward_adds_yaw_term(task_cls):
    task = task_cls()
    states, sensors, controls = _make_spot_rollout_inputs(task)
    paper_reward = task.reward(states, sensors, controls)

    task.modified_reward = True
    object_quat = states[..., task.object_pose_start + 3 : task.object_pose_start + 7]
    yaw_term = -task.w_orientation * (1.0 - np.cos(quat_yaw(object_quat) - task.goal_yaw)).mean(-1)
    np.testing.assert_allclose(task.reward(states, sensors, controls), paper_reward + yaw_term)


def test_object_push_modified_reward_success_requires_goal_yaw():
    task = SpotTPush()
    task.reset()
    idx = task.object_pose_start
    task.data.qvel[:] = 0.0
    task.data.qpos[idx : idx + 3] = task.config.goal_position
    yaw = np.pi / 2
    task.data.qpos[idx + 3 : idx + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    assert task.success(task.model, task.data)  # paper reward: position and speed only

    task.modified_reward = True
    assert not task.success(task.model, task.data)
    task.data.qpos[idx + 3 : idx + 7] = [1.0, 0.0, 0.0, 0.0]
    assert task.success(task.model, task.data)
