import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
from judo.tasks import get_registered_tasks

import sumo.tasks  # noqa: F401 -- register tasks
from sumo.app.dora.wbc_simulation import WbcSimulation
from sumo.tasks import ALMA_D2_NATIVE_TASKS, ALMA_D2_SPOT_TASKS, ALMA_D2_TASK_NAMES, ALMA_D2_TASK_SUFFIXES
from sumo.tasks.alma_d2.alma_d2_base import ALMA_D2_WBC_SPEC_ENV, AlmaD2Base, wbc_spec_env_var
from sumo.tasks.alma_d2.alma_d2_constants import (
    ALMA_D2_VARIANTS,
    HOME_QPOS,
    JOINT_NAMES,
    STANDING_HEIGHT,
)
from sumo.utils.backends import ROLLOUT_BACKEND_REGISTRY, SIMULATION_BACKEND_REGISTRY
from sumo.wbc import WbcController, load_wbc_spec
from sumo.wbc.observations import ObservationBuilder, ObservationContext
from sumo.wbc.policy import OnnxPolicyModel
from sumo.wbc.rollout import WbcRolloutBackend
from sumo.wbc.spec import SPEC_DIR, WbcSpec, _per_joint

REPO_ROOT = Path(__file__).resolve().parents[1]
URDF_DIR = REPO_ROOT.parent / "rsl_assets" / "Alma-D2" / "urdf"
STUB_SPEC = SPEC_DIR / "alma_d2_stub.yaml"
TEMPLATE_SPEC = SPEC_DIR / "alma_d2_wbc.template.yaml"
G1_ONNX = REPO_ROOT / "g1_extensions" / "policy" / "g1_velocity_policy.onnx"
HOOK_SCENE = ALMA_D2_VARIANTS["hook"].scene_xml

VARIANTS = list(ALMA_D2_VARIANTS)
# Total URDF mass per variant; guards against inertia lost when fusing fixed links.
URDF_MASS = {"hook": 63.793, "no_hook": 63.693}

pytestmark = pytest.mark.filterwarnings("ignore:Stub WBC")


@pytest.fixture(autouse=True)
def _default_spec(monkeypatch):
    monkeypatch.delenv(ALMA_D2_WBC_SPEC_ENV, raising=False)
    for variant in VARIANTS:
        monkeypatch.delenv(wbc_spec_env_var(variant), raising=False)


def _task_cls(name: str) -> type[AlmaD2Base]:
    return get_registered_tasks()[name].task_type  # type: ignore[return-value]


def _robot_qpos_adr(model: mujoco.MjModel) -> int:
    """Qpos address of the robot's free joint (task scenes may contain other free bodies)."""
    root = model.body_rootid[model.jnt_bodyid[model.joint("LF_HAA").id]]
    free = [
        j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and model.jnt_bodyid[j] == root
    ]
    return int(model.jnt_qposadr[free[0]])


# --- Model ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
def test_model_matches_urdf(variant):
    model = mujoco.MjModel.from_xml_path(str(ALMA_D2_VARIANTS[variant].scene_xml))
    assert model.nu == 18
    assert [model.actuator(i).name for i in range(model.nu)] == JOINT_NAMES
    assert [model.joint(model.actuator_trnid[i, 0]).name for i in range(model.nu)] == JOINT_NAMES
    assert model.body_subtreemass[model.body("base").id] == pytest.approx(URDF_MASS[variant], abs=1e-3)
    np.testing.assert_allclose(model.jnt_range[model.joint("EL_FLE").id], [0.0, 3.0915927], atol=1e-4)
    has_hook_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "hook") >= 0
    assert has_hook_site == ALMA_D2_VARIANTS[variant].has_hook


def test_variants_differ_only_by_hook():
    hook = mujoco.MjModel.from_xml_path(str(ALMA_D2_VARIANTS["hook"].scene_xml))
    no_hook = mujoco.MjModel.from_xml_path(str(ALMA_D2_VARIANTS["no_hook"].scene_xml))
    assert hook.nbody == no_hook.nbody and hook.njnt == no_hook.njnt
    for attr in ("body_pos", "body_quat", "jnt_axis", "jnt_range", "actuator_ctrlrange"):
        np.testing.assert_allclose(getattr(hook, attr), getattr(no_hook, attr), err_msg=attr)
    mass_diff = hook.body_mass - no_hook.body_mass
    assert np.count_nonzero(np.abs(mass_diff) > 1e-9) == 1
    assert mass_diff[hook.body("dynaarm_WRIST_2").id] == pytest.approx(0.1)  # the hook
    assert hook.ngeom == no_hook.ngeom + 2  # hook visual + collision mesh


@pytest.mark.skipif(not URDF_DIR.exists(), reason="rsl_assets checkout not found next to sumo")
def test_no_hook_urdf_is_hook_urdf_without_hook():
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_alma_d2_mjcf", REPO_ROOT / "scripts" / "build_alma_d2_mjcf.py")
    assert spec is not None and spec.loader is not None
    converter = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = converter  # dataclasses in the module look themselves up here
    spec.loader.exec_module(converter)
    converter.check_variant_pair(URDF_DIR / "alma_hook.urdf", URDF_DIR / "alma_no_hook.urdf")


@pytest.mark.parametrize("variant", VARIANTS)
def test_home_pose_feet_on_ground_without_self_collision(variant):
    model = mujoco.MjModel.from_xml_path(str(ALMA_D2_VARIANTS[variant].scene_xml))
    data = mujoco.MjData(model)
    data.qpos[:] = HOME_QPOS
    mujoco.mj_forward(model, data)
    for leg in ("LF", "RF", "LH", "RH"):
        geom = model.geom(f"{leg}_foot_collision").id
        bottom = data.geom_xpos[geom][2] - model.geom_size[geom][0]
        assert 0.0 <= bottom < 0.002
    assert data.ncon == 0


# --- Spec ----------------------------------------------------------------------------------------------------


def test_stub_spec_validates():
    spec = load_wbc_spec(STUB_SPEC)
    model = mujoco.MjModel.from_xml_path(str(HOOK_SCENE))
    spec.validate(model)
    assert spec.physics_substeps(model) == 4
    assert spec.joint_names == JOINT_NAMES
    np.testing.assert_allclose(spec.default_joint_pos, HOME_QPOS[7:])


def test_template_spec_parses():
    spec = load_wbc_spec(TEMPLATE_SPEC)
    assert spec.policy_type == "onnx"
    assert spec.policy_path == TEMPLATE_SPEC.parent / "alma_d2_wbc.onnx"
    assert len(spec.observations) > 0
    model = mujoco.MjModel.from_xml_path(str(HOOK_SCENE))
    with pytest.raises(ValueError, match="ONNX policy not found"):
        spec.validate(model)


def test_per_joint_resolution():
    names = ["LF_HAA", "LF_HFE", "SH_ROT"]
    np.testing.assert_allclose(_per_joint(2.0, names, "k"), [2.0, 2.0, 2.0])
    np.testing.assert_allclose(_per_joint({".*_HAA|SH_.*": 1.0, "LF_HFE": 3.0}, names, "k"), [1.0, 3.0, 1.0])
    with pytest.raises(ValueError, match="no value for joints"):
        _per_joint({"LF_.*": 1.0}, names, "k")
    with pytest.raises(ValueError, match="matches no joint"):
        _per_joint({"LF_.*": 1.0, "RH_.*": 1.0, "SH_ROT": 0.0}, names, "k")


def test_env_var_selects_spec(monkeypatch, tmp_path):
    shared = tmp_path / "shared.yaml"
    shared.write_text(STUB_SPEC.read_text().replace("name: alma_d2_stub", "name: shared"))
    no_hook_only = tmp_path / "no_hook.yaml"
    no_hook_only.write_text(STUB_SPEC.read_text().replace("name: alma_d2_stub", "name: no_hook_only"))
    monkeypatch.setenv(ALMA_D2_WBC_SPEC_ENV, str(shared))
    monkeypatch.setenv(wbc_spec_env_var("no_hook"), str(no_hook_only))
    assert _task_cls("alma_d2_hook_base")().wbc_spec.name == "shared"
    assert _task_cls("alma_d2_no_hook_base")().wbc_spec.name == "no_hook_only"


# --- Observations --------------------------------------------------------------------------------------------


def _spec_with_observations(observations: list[dict]) -> WbcSpec:
    spec = load_wbc_spec(STUB_SPEC)
    from sumo.wbc.spec import ObservationTerm

    spec.observations = [ObservationTerm(**o) for o in observations]
    return spec


def test_base_frame_observations():
    model = mujoco.MjModel.from_xml_path(str(HOOK_SCENE))
    spec = _spec_with_observations(
        [{"term": "base_lin_vel"}, {"term": "base_ang_vel"}, {"term": "projected_gravity"}, {"term": "joint_pos_rel"}]
    )
    builder = ObservationBuilder(spec, model)
    yaw = np.pi / 2
    qpos = HOME_QPOS.copy()
    qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    qvel = np.zeros(model.nv)
    qvel[0:3] = [1.0, 0.0, 0.0]  # world-frame linear velocity along +x
    qvel[3:6] = [0.0, 0.0, 0.5]  # local angular velocity
    ctx = ObservationContext(
        qpos=qpos[None], qvel=qvel[None], command=spec.command_defaults[None], last_action=np.zeros((1, 18))
    )
    obs = builder.build(ctx)[0]
    np.testing.assert_allclose(obs[0:3], [0.0, -1.0, 0.0], atol=1e-6)  # base yawed +90deg sees +x_world as -y
    np.testing.assert_allclose(obs[3:6], [0.0, 0.0, 0.5], atol=1e-6)
    np.testing.assert_allclose(obs[6:9], [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(obs[9:], 0.0, atol=1e-6)


def test_site_observations_use_kinematics():
    model = mujoco.MjModel.from_xml_path(str(HOOK_SCENE))
    spec = _spec_with_observations([{"term": "site_pos_b", "params": {"site": "hook"}}])
    wbc = WbcController(spec, model)
    data = mujoco.MjData(model)
    data.qpos[:] = HOME_QPOS
    data.qpos[0:2] = [3.0, -2.0]  # base translation must not change the base-frame position
    mujoco.mj_kinematics(model, data)
    ctx = ObservationContext(
        qpos=data.qpos[None].copy(),
        qvel=np.zeros((1, model.nv)),
        command=spec.command_defaults[None],
        last_action=np.zeros((1, 18)),
    )
    ctx.site_xpos, ctx.site_xmat = wbc._site_poses(ctx.qpos, ctx.qvel, [mujoco.MjData(model)])
    hook_b = wbc.obs_builder.build(ctx)[0]
    expected = data.site_xpos[model.site("hook").id] - data.qpos[0:3]
    np.testing.assert_allclose(hook_b, expected, atol=1e-6)


def test_unknown_observation_term_is_rejected():
    model = mujoco.MjModel.from_xml_path(str(HOOK_SCENE))
    with pytest.raises(ValueError, match="Unknown observation terms"):
        ObservationBuilder(_spec_with_observations([{"term": "foot_contacts"}]), model)


# --- Policies ------------------------------------------------------------------------------------------------


def test_stub_policy_tracks_arm_commands():
    model = mujoco.MjModel.from_xml_path(str(HOOK_SCENE))
    spec = load_wbc_spec(STUB_SPEC)
    wbc = WbcController(spec, model)
    command = spec.command_defaults.copy()
    command[spec.command_names.index("SH_FLE")] = 0.7
    action = wbc.act(HOME_QPOS[None], np.zeros((1, model.nv)), command[None], np.zeros((1, 18)))
    ctrl = wbc.action_to_ctrl(action)[0]
    expected = HOME_QPOS[7:].copy()
    expected[JOINT_NAMES.index("SH_FLE")] = 0.7
    np.testing.assert_allclose(ctrl, expected)


@pytest.mark.skipif(not G1_ONNX.exists(), reason="G1 ONNX policy not available")
def test_onnx_policy_model_batches_fixed_batch_export():
    spec = WbcSpec(
        name="g1",
        policy_type="onnx",
        policy_path=G1_ONNX,
        control_dt=0.02,
        joint_names=[f"j{i}" for i in range(29)],
        default_joint_pos=np.zeros(29),
        action_scale=np.ones(29),
        stiffness=None,
        damping=None,
        effort_limit=None,
        commands=[],
        observations=[],
    )
    policy = OnnxPolicyModel(spec, obs_dim=99)
    obs = np.random.default_rng(0).standard_normal((4, 99)).astype(np.float32)
    actions = policy(obs, np.zeros((4, 0)))
    assert actions.shape == (4, 29)
    single = policy(obs[1:2], np.zeros((1, 0)))
    np.testing.assert_allclose(actions[1], single[0], atol=1e-6)
    with pytest.raises(ValueError, match="expects 99 observations"):
        OnnxPolicyModel(spec, obs_dim=50)


# --- Tasks ---------------------------------------------------------------------------------------------------


def test_every_task_registered_for_every_variant():
    tasks = get_registered_tasks()
    assert len(ALMA_D2_SPOT_TASKS) == 23  # every Spot task except spot_base, whose counterpart is `base`
    assert len(ALMA_D2_TASK_NAMES) == len(VARIANTS) * len(ALMA_D2_TASK_SUFFIXES)
    for variant in VARIANTS:
        for suffix in ALMA_D2_TASK_SUFFIXES:
            entry = tasks[f"alma_d2_{variant}_{suffix}"]
            assert entry.task_type.variant is ALMA_D2_VARIANTS[variant]
            parent = ALMA_D2_NATIVE_TASKS[suffix][0] if suffix in ALMA_D2_NATIVE_TASKS else None
            if parent is None:
                parent = tasks[ALMA_D2_SPOT_TASKS[suffix]].task_type
                assert issubclass(entry.task_config_type, tasks[ALMA_D2_SPOT_TASKS[suffix]].task_config_type)
            assert issubclass(entry.task_type, parent)
            assert entry.rollout_backend == f"mujoco_alma_d2_{variant}"
            assert entry.rollout_backend in ROLLOUT_BACKEND_REGISTRY
            assert entry.simulation_backend == "mujoco_alma_d2"
    assert SIMULATION_BACKEND_REGISTRY["mujoco_alma_d2"] is WbcSimulation


@pytest.mark.parametrize("task_name", ALMA_D2_TASK_NAMES)
def test_task_loads_its_variant(task_name):
    task = _task_cls(task_name)()
    variant = task.variant
    assert task_name.startswith(f"alma_d2_{variant.name}_")
    model = task.model
    has_hook_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "hook") >= 0
    assert has_hook_site == variant.has_hook
    robot_root = model.body_rootid[model.jnt_bodyid[model.joint("LF_HAA").id]]
    assert model.body_subtreemass[robot_root] == pytest.approx(URDF_MASS[variant.name], abs=1e-3)
    assert model.nu == 18
    assert model.opt.timestep == pytest.approx(0.005)


@pytest.mark.parametrize("task_name", ALMA_D2_TASK_NAMES)
def test_task_dimensions(task_name):
    task = _task_cls(task_name)()
    config_cls = get_registered_tasks()[task_name].task_config_type
    assert isinstance(task.config, config_cls)
    assert task.nu == 6  # stub: the six arm joint targets
    assert task.actuator_ctrlrange.shape == (6, 2)
    assert np.all(task.actuator_ctrlrange[:, 0] <= task.default_command)
    assert np.all(task.default_command <= task.actuator_ctrlrange[:, 1])
    assert task.dt == pytest.approx(0.02)
    ncmd = len(task.wbc_spec.commands)
    assert task.task_to_sim_ctrl(task.default_command).shape == (ncmd,)
    assert task.task_to_sim_ctrl(np.zeros((5, 6))).shape == (5, ncmd)
    full = task.task_to_sim_ctrl(np.ones((3, 7, 6)))
    assert full.shape == (3, 7, ncmd)
    np.testing.assert_allclose(full[..., :3], 0.0)  # base commands held at their defaults
    np.testing.assert_allclose(full[..., 3:], 1.0)


@pytest.mark.parametrize("task_name", ALMA_D2_TASK_NAMES)
def test_task_reset(task_name):
    task = _task_cls(task_name)()
    task.data.qpos[:] = 0.0
    task.reset()
    base = _robot_qpos_adr(task.model)
    assert task.data.qpos[base + 2] == pytest.approx(STANDING_HEIGHT)
    np.testing.assert_allclose(task.data.qpos[base + 7 : base + 25], HOME_QPOS[7:])


@pytest.mark.parametrize("task_name", ALMA_D2_TASK_NAMES)
def test_task_reward_shape_from_rollout(task_name):
    task = _task_cls(task_name)()
    backend = ROLLOUT_BACKEND_REGISTRY[get_registered_tasks()[task_name].rollout_backend](task.model, 3)
    controls = np.tile(task.default_command, (3, 10, 1))
    x0 = np.concatenate([task.data.qpos, task.data.qvel])
    states, sensors, policy_out = backend.rollout(x0, task.task_to_sim_ctrl(controls))
    assert states.shape == (3, 10, task.model.nq + task.model.nv)
    assert sensors.shape == (3, 10, task.model.nsensordata)
    assert policy_out is None
    rewards = task.reward(states, sensors, controls)
    assert rewards.shape == (3,)
    assert np.all(np.isfinite(rewards))


@pytest.mark.parametrize("variant", VARIANTS)
def test_rollout_backend_matches_simulation(variant):
    """The planner's rollouts and the simulation must run the same closed loop."""
    task_name = f"alma_d2_{variant}_reach"
    task = _task_cls(task_name)()
    sim = WbcSimulation(init_task=task_name)
    rng = np.random.default_rng(0)
    low, high = task.actuator_ctrlrange.T
    # Small arm motions: arm-on-body contacts are chaotic and would test contact sensitivity instead.
    controls = task.default_command + 0.1 * (high - low) * rng.uniform(-1, 1, size=(25, task.nu))

    backend = WbcRolloutBackend(task.model, num_threads=2, spec=task.wbc_spec)
    x0 = np.concatenate([sim.task.data.qpos, sim.task.data.qvel])
    states, _, _ = backend.rollout(x0, task.task_to_sim_ctrl(np.stack([controls, controls])))
    np.testing.assert_allclose(states[0], states[1])

    # Not bit-exact: mujoco.rollout restarts the constraint solver's warm start at every policy step, while the
    # simulation carries it over. The drift stays well below a millimeter/milliradian over 0.5 s.
    for t in range(len(controls)):
        sim.step(controls[t])
        data = sim.task.data
        assert all(sim.task.model.geom_bodyid[c.geom1] == 0 for c in data.contact[: data.ncon])  # feet only
        sim_state = np.concatenate([data.qpos, data.qvel])
        np.testing.assert_allclose(states[0, t, : task.model.nq], sim_state[: task.model.nq], atol=1e-3)


@pytest.mark.parametrize("variant", VARIANTS)
def test_stub_stands_for_three_seconds(variant):
    sim = WbcSimulation(init_task=f"alma_d2_{variant}_base")
    command = sim.task.default_command
    for _ in range(int(3.0 / sim.task.dt)):
        sim.step(command)
    assert not sim.task.failure(sim.task.model, sim.task.data)
    assert sim.task.data.qpos[2] > STANDING_HEIGHT - 0.03
    np.testing.assert_allclose(sim.task.data.qpos[3:7], [1, 0, 0, 0], atol=0.02)


# --- Spot task ports -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", list(ALMA_D2_SPOT_TASKS))
def test_spot_port_keeps_scene_and_sensors(suffix):
    spot = get_registered_tasks()[ALMA_D2_SPOT_TASKS[suffix]].task_type()
    alma = _task_cls(f"alma_d2_hook_{suffix}")()
    spot_sensors = [spot.model.sensor(i).name for i in range(spot.model.nsensor)]
    alma_sensors = [alma.model.sensor(i).name for i in range(alma.model.nsensor)]
    assert alma_sensors == spot_sensors
    for i in range(spot.model.nsensor):
        assert alma.model.sensor_dim[i] == spot.model.sensor_dim[i]
    # Same objects (free/hinge joints outside the robot), in the same order.
    spot_objects = [spot.model.joint(j).name for j in range(spot.model.njnt) if spot.model.jnt_bodyid[j] > 0][20:]
    robot_joints = {"base", *JOINT_NAMES}
    alma_objects = [
        alma.model.joint(j).name for j in range(alma.model.njnt) if alma.model.joint(j).name not in robot_joints
    ]
    assert sorted(alma_objects) == sorted(spot_objects)
    assert type(alma.config).__mro__[1] is type(spot.config)


def test_spot_aliases_follow_alma_frames():
    task = _task_cls("alma_d2_no_hook_tire_push")()
    model, data = task.model, task.data
    mujoco.mj_forward(model, data)
    site = lambda name: model.site(name).id  # noqa: E731
    np.testing.assert_allclose(data.site_xpos[site("site_arm_link_fngr")], data.site_xpos[site("tool")])
    gripper = data.site_xmat[site("site_arm_link_wr1")].reshape(3, 3)
    tool = data.site_xmat[site("tool")].reshape(3, 3)
    np.testing.assert_allclose(gripper[:, 0], tool[:, 2], atol=1e-9)  # gripper forward = flange normal
    np.testing.assert_allclose(data.site_xpos[site("site_front_left")], data.site_xpos[site("LF_foot")])
    np.testing.assert_allclose(data.site_xpos[site("site_body")], data.xpos[model.body("body").id])


@pytest.mark.parametrize("suffix", ["barrier_upright", "barrier_drag", "tire_rack_drag"])
def test_grasp_terms_disabled_without_gripper(suffix):
    task = _task_cls(f"alma_d2_hook_{suffix}")()
    qpos = np.zeros((2, 3, task.model.nq))
    is_grasping, is_false_grasp, position_error = task.grasp_state(qpos, np.zeros((2, 3, task.nu)))
    assert not is_grasping.any() and not is_false_grasp.any() and not position_error.any()


def test_spot_port_reward_is_spot_reward_minus_command_cost():
    task = _task_cls("alma_d2_hook_tire_push")()
    backend = ROLLOUT_BACKEND_REGISTRY["mujoco_alma_d2_hook"](task.model, 2)
    controls = np.tile(task.default_command, (2, 10, 1))
    controls[1] += 0.2
    states, sensors, _ = backend.rollout(
        np.concatenate([task.data.qpos, task.data.qvel]), task.task_to_sim_ctrl(controls)
    )
    spot_cls = get_registered_tasks()["spot_tire_push"].task_type
    spot_reward = spot_cls.reward(task, states, sensors, task.to_spot_controls(controls))
    expected = spot_reward - task.config.w_wbc_command * task.command_cost(controls)
    np.testing.assert_allclose(task.reward(states, sensors, controls), expected)
    assert task.command_cost(controls)[0] == 0.0 and task.command_cost(controls)[1] > 0.0


@pytest.mark.parametrize("suffix", ["box_push", "chair_push", "rack_push", "tire_push", "cone_push"])
def test_spot_port_resets_never_overlap_robot_and_object(suffix):
    task = _task_cls(f"alma_d2_no_hook_{suffix}")()
    np.random.seed(0)
    for _ in range(15):
        task.reset()
        assert not task._robot_touches_objects(task.data.qpos)
