# Copyright (c) 2025-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Headless MPC benchmark of the Spot object-push tasks: N episodes per task, one CSV row per episode.

    pixi run python scripts/benchmark.py                                  # our 6 object tasks, paper reward
    pixi run python scripts/benchmark.py --modified_reward                # our 6 object tasks, with the yaw reward
    pixi run python scripts/benchmark.py --tasks spot_t_push spot_mug_push --episodes 10
    pixi run python scripts/benchmark.py --summarize-only                 # rebuild results.csv / summary.csv

Default tasks: the object-push tasks we created (MODIFIED_REWARD_TASKS): T, large T, table, chair with backrest, U and
mug. By default they use the main paper's Move reward (Sumo, Sec. IV-A, Eq. 3: goal distance + gripper distance +
object velocity). The paper's own Move/Upright tasks (PAPER_MOVE_TASKS, PAPER_UPRIGHT_TASKS) can still be run with
--tasks.

--modified_reward uses the modified reward instead: Eq. 3 plus a yaw-alignment term towards the goal yaw
(SpotTPush.modified_reward). Episodes then end when the object is also within 15 deg of the goal yaw ("pose success").
The paper's own tasks have no modified reward.

Success follows the paper, independently of each task's own success() (whose tolerances differ):
    Move    object within 0.1 m of the goal and slower than 0.05 m/s, within the time limit (30 s);
    Upright object within 0.1 rad of upright and turning slower than 0.05 rad/s, within the time limit.
An episode ends at paper success, at a fall, or at the time limit.

Output (in --output-dir/paper_reward, or --output-dir/modified_reward with --modified_reward):
    tasks/<task>.csv   per-episode rows, appended as each episode finishes; a rerun skips episodes already there
    results.csv        all tasks' rows together
    summary.csv        per-task aggregates

Episode i of every task uses random seed --seed-offset + i, so reruns see the same initial conditions.
"""

from __future__ import annotations

import csv
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro

PAPER_MOVE_TASKS = (
    "spot_box_push",
    "spot_chair_push",
    "spot_cone_push",
    "spot_rack_push",
    "spot_tire_push",
    "spot_t_push",
    "spot_t_push_large",
    "spot_table_push",
    "spot_newchair_push",
    "spot_u_push",
    "spot_mug_push",
)
PAPER_UPRIGHT_TASKS = (
    "spot_box_upright",
    "spot_chair_upright",
    "spot_cone_upright",
    "spot_rack_upright",
    "spot_tire_upright",
)
# Tasks with a modified reward (sumo.tasks.spot.spot_t_push.SpotTPush.modified_reward).
MODIFIED_REWARD_TASKS = (
    "spot_t_push",
    "spot_t_push_large",
    "spot_table_push",
    "spot_newchair_push",
    "spot_u_push",
    "spot_mug_push",
)
# Upright means the object's z axis points up, except for the tire, which stands on its tread (y axis horizontal).
Y_HORIZONTAL_UPRIGHT_TASKS = {"spot_tire_upright"}

# Paper success thresholds (Sec. IV-A).
MOVE_POSITION_TOL = 0.1  # m
MOVE_VELOCITY_TOL = 0.05  # m/s
UPRIGHT_ANGLE_TOL = 0.1  # rad
UPRIGHT_ANGULAR_VELOCITY_TOL = 0.05  # rad/s
POSE_YAW_TOL = np.deg2rad(15.0)  # rad, pose success (the modified reward's success check)

SPOT_FALL_HEIGHT = 0.35
ROBOT_FREE_JOINTS = {"spot": "base", "g1": "floating_base_joint"}

# Columns of the per-episode CSV, in order.
COLUMNS = [
    "task",  # registered task name
    "task_type",  # move | upright | other
    "robot",  # spot | g1
    "episode",  # episode index
    "seed",  # numpy seed used for the reset
    "reward",  # paper (Eq. 3 / Eq. 4) | modified (Eq. 3 + yaw alignment)
    "object_joint",  # free joint whose body is tracked as "the object" (the first non-robot free joint if several)
    "object_mass_kg",
    "paper_success",  # paper success criterion met within the time limit
    "time_to_paper_success_s",  # first time it was met; empty if never
    "pose_success",  # Move: paper success with the object also within 15 deg of the goal yaw, at the same time
    "time_to_pose_success_s",
    "task_success",  # the task's own success() was met at some point (task-specific tolerances)
    "time_to_task_success_s",
    "robot_fell",  # robot base dropped below its fall height (Spot 0.35 m)
    "time_fell_s",
    "task_failure",  # the task's own failure() was met at some point
    "end_reason",  # success (paper success; pose success with --modified_reward) | fell | timeout
    "sim_time_s",  # simulated time when the episode ended
    "wall_time_s",
    "goal_x",  # Move tasks only
    "goal_y",
    "goal_z",
    "initial_pos_error_m",  # Move: 3D distance object -> goal at the start (the quantity the paper thresholds)
    "final_pos_error_m",  # Move: 3D distance object -> goal at the end
    "final_pos_error_xy_m",  # Move: horizontal distance object -> goal at the end
    "min_pos_error_m",  # Move: smallest 3D distance to the goal during the episode
    "goal_yaw_deg",  # Move: goal heading (0 unless a task sets goal_yaw); only optimised with --modified_reward
    "initial_yaw_error_deg",  # Move: |object yaw - goal yaw|, wrapped to [0, 180]
    "final_yaw_error_deg",
    "min_yaw_error_deg",
    "final_rotation_error_deg",  # Move: full 3D angle between the object's and the goal orientation (upright, goal yaw)
    "initial_upright_error_deg",  # Upright: angle from upright at the start
    "final_upright_error_deg",  # Upright: angle from upright at the end
    "min_upright_error_deg",  # Upright: smallest angle from upright during the episode
    "final_object_speed_m_s",
    "final_object_angular_speed_rad_s",
    "final_object_yaw_deg",  # object heading at the end
    "final_object_tilt_deg",  # angle between the object's z axis and vertical at the end
    "max_object_tilt_deg",
    "object_path_length_m",  # horizontal distance the object travelled
    "robot_path_length_m",  # horizontal distance the robot base travelled
    "mean_best_reward",  # mean over planning steps of the best sampled rollout's reward
]


@dataclass
class BenchmarkConfig:
    """Headless MPC benchmark of the Spot Move/Upright tasks."""

    tasks: tuple[str, ...] = ()
    """Task names to run; empty runs the object-push tasks we created (MODIFIED_REWARD_TASKS)."""
    episodes: int = 100
    episode_length_s: float = 30.0
    """Time limit per episode (the paper uses 30 s)."""
    modified_reward: bool = False
    """Use the modified reward (Eq. 3 + yaw alignment) on the object-push tasks we created."""
    stop_on_success: bool = True
    """End an episode at paper success (pose success with --modified_reward)."""
    stop_on_failure: bool = True
    """End an episode as soon as the robot falls."""
    optimizer: str = "cem"
    seed_offset: int = 0
    output_dir: str = "benchmark_results"
    workers: int = 1
    """Tasks run in parallel. Each controller already uses one thread per rollout, so >1 mostly helps on machines
    with many cores."""
    summarize_only: bool = False


def task_type_of(task_name: str) -> str:
    if task_name in PAPER_MOVE_TASKS:
        return "move"
    if task_name in PAPER_UPRIGHT_TASKS:
        return "upright"
    return "other"


def robot_of(task_name: str) -> str:
    return "g1" if task_name.startswith("g1_") else "spot"


# ---------------------------------------------------------------------------------------------------------------
# Object/goal measurements
# ---------------------------------------------------------------------------------------------------------------


def _rotation(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat / np.linalg.norm(quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def tilt_rad(quat: np.ndarray) -> float:
    """Angle between the body z axis and world z."""
    return float(np.arccos(np.clip(_rotation(quat)[2, 2], -1.0, 1.0)))


def yaw_rad(quat: np.ndarray) -> float:
    rot = _rotation(quat)
    return float(np.arctan2(rot[1, 0], rot[0, 0]))


def wrap_deg(angle_rad: float) -> float:
    """|angle| wrapped to [0, 180] degrees."""
    return abs(float(np.degrees(np.arctan2(np.sin(angle_rad), np.cos(angle_rad)))))


class _Probe:
    """Reads object/robot/goal quantities generically from a task."""

    def __init__(self, task, task_name: str) -> None:
        import mujoco

        model = task.model
        robot_joint = model.joint(ROBOT_FREE_JOINTS[robot_of(task_name)])
        self.robot_qpos = int(model.jnt_qposadr[robot_joint.id])
        robot_root = model.body_rootid[model.jnt_bodyid[robot_joint.id]]

        object_name = getattr(task, "object_name", None)
        if object_name is not None:
            object_joint = model.joint(f"{object_name}_joint")
        else:
            free = [
                j
                for j in range(model.njnt)
                if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and model.body_rootid[model.jnt_bodyid[j]] != robot_root
            ]
            if not free:
                raise ValueError(f"{task_name} has no free object to measure")
            object_joint = model.joint(free[0])
        self.object_joint = object_joint.name
        self.object_qpos = int(model.jnt_qposadr[object_joint.id])
        self.object_qvel = int(model.jnt_dofadr[object_joint.id])
        self.object_mass = float(model.body_subtreemass[model.jnt_bodyid[object_joint.id]])

        self.fall_height = getattr(task.config, "fall_threshold", None) if robot_of(task_name) == "g1" else SPOT_FALL_HEIGHT
        self.y_horizontal_upright = task_name in Y_HORIZONTAL_UPRIGHT_TASKS
        self.goal_yaw = float(getattr(task, "goal_yaw", 0.0))
        self.goal_quat = np.array([np.cos(self.goal_yaw / 2), 0.0, 0.0, np.sin(self.goal_yaw / 2)])
        self.goal = np.full(3, np.nan)
        goal = getattr(task.config, "goal_position", None)
        if goal is not None:
            goal = np.asarray(goal, dtype=float).ravel()[:3]
            self.goal[: len(goal)] = goal

    def pose(self, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return qpos[self.object_qpos : self.object_qpos + 3].copy(), qpos[self.object_qpos + 3 : self.object_qpos + 7].copy()

    def speeds(self, qvel: np.ndarray) -> tuple[float, float]:
        linear = float(np.linalg.norm(qvel[self.object_qvel : self.object_qvel + 3]))
        angular = float(np.linalg.norm(qvel[self.object_qvel + 3 : self.object_qvel + 6]))
        return linear, angular

    def pos_error(self, pos: np.ndarray) -> float:
        return float(np.linalg.norm(pos - self.goal))

    def yaw_error_deg(self, quat: np.ndarray) -> float:
        return wrap_deg(yaw_rad(quat) - self.goal_yaw)

    def rotation_error_deg(self, quat: np.ndarray) -> float:
        """Geodesic angle between the object orientation and the goal orientation (upright, at the goal yaw)."""
        dot = abs(float(np.dot(quat, self.goal_quat))) / float(np.linalg.norm(quat))
        return float(np.degrees(2.0 * np.arccos(np.clip(dot, 0.0, 1.0))))

    def upright_error(self, quat: np.ndarray) -> float:
        """Angle from upright, in radians."""
        if self.y_horizontal_upright:
            return float(abs(np.arcsin(np.clip(_rotation(quat)[2, 1], -1.0, 1.0))))
        return tilt_rad(quat)


# ---------------------------------------------------------------------------------------------------------------
# One task
# ---------------------------------------------------------------------------------------------------------------


def run_task(task_name: str, cfg: BenchmarkConfig, csv_path: Path, done: set[int]) -> int:
    """Run the missing episodes of one task, appending a CSV row after each. Returns the number of episodes run."""
    from judo.app.structs import MujocoState
    from judo.optimizers import get_registered_optimizers
    from judo.tasks import get_registered_tasks

    import sumo.controller  # noqa: F401 -- register controller/optimizer overrides
    import sumo.tasks  # noqa: F401 -- register all sumo tasks
    from sumo.controller import Controller, ControllerConfig
    from sumo.run_mpc.run_mpc import _create_sim, _make_condition_checker
    from sumo.utils.backends import ROLLOUT_BACKEND_REGISTRY

    todo = [i for i in range(cfg.episodes) if i not in done]
    if not todo:
        return 0

    # Same setup as sumo.run_mpc: the task's registered backends and its controller/optimizer overrides.
    sim = _create_sim(task_name)
    task = sim.task
    optimizer_cls, optimizer_config_cls = get_registered_optimizers()[cfg.optimizer]
    optimizer_config = optimizer_config_cls()
    optimizer_config.set_override(task_name)
    controller_config = ControllerConfig()
    controller_config.set_override(task_name)
    controller = Controller(
        controller_config,
        task,
        optimizer_cls(optimizer_config, task.nu),
        rollout_backend=get_registered_tasks()[task_name].rollout_backend,
        rollout_backend_registry=ROLLOUT_BACKEND_REGISTRY,
    )
    task_type = task_type_of(task_name)
    modified = cfg.modified_reward and hasattr(task, "modified_reward")
    if modified:
        task.modified_reward = True  # the controller holds this same task object, so its rollouts use this reward
    probe = _Probe(task, task_name)
    check_success = _make_condition_checker(getattr(task, "success", None))
    check_failure = _make_condition_checker(getattr(task, "failure", None))

    def paper_success(pos: np.ndarray, quat: np.ndarray, qvel: np.ndarray) -> bool:
        linear, angular = probe.speeds(qvel)
        if task_type == "move":
            return probe.pos_error(pos) < MOVE_POSITION_TOL and linear < MOVE_VELOCITY_TOL
        if task_type == "upright":
            return probe.upright_error(quat) < UPRIGHT_ANGLE_TOL and angular < UPRIGHT_ANGULAR_VELOCITY_TOL
        return False

    def pose_success(pos: np.ndarray, quat: np.ndarray, qvel: np.ndarray) -> bool:
        return task_type == "move" and paper_success(pos, quat, qvel) and np.radians(probe.yaw_error_deg(quat)) < POSE_YAW_TOL

    sim_dt = task.sim_model.opt.timestep
    steps_per_plan = max(1, int((1.0 / controller.controller_cfg.control_freq) / sim_dt))
    steps_per_ctrl = max(1, int(task.model.opt.timestep / sim_dt))
    num_steps = int(cfg.episode_length_s / sim_dt) + 1

    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()

        for episode in todo:
            seed = cfg.seed_offset + episode
            np.random.seed(seed)
            task.reset()
            controller.reset()
            task.data.time = 0.0
            start_wall = time.perf_counter()

            pos, quat = probe.pose(task.data.qpos)
            initial_pos_error, initial_upright_error = probe.pos_error(pos), probe.upright_error(quat)
            initial_yaw_error = probe.yaw_error_deg(quat)
            min_pos_error, min_upright_error, max_tilt = initial_pos_error, initial_upright_error, tilt_rad(quat)
            min_yaw_error = initial_yaw_error
            prev_obj_xy = pos[:2].copy()
            prev_robot_xy = task.data.qpos[probe.robot_qpos : probe.robot_qpos + 2].copy()
            object_path = robot_path = 0.0
            reached = posed = task_success = task_failure = fell = False
            time_reached = time_posed = time_task_success = time_fell = None
            rewards = []
            action = None
            end_reason, t = "timeout", 0.0

            for step in range(num_steps):
                t = step * sim_dt
                if step % steps_per_plan == 0:
                    controller.update_states(
                        MujocoState(
                            time=t,
                            qpos=np.array(task.data.qpos),
                            qvel=np.array(task.data.qvel),
                            mocap_pos=np.array(task.data.mocap_pos),
                            mocap_quat=np.array(task.data.mocap_quat),
                            sim_metadata={},
                        )
                    )
                    controller.update_action()
                    rewards.append(float(controller.rewards.max()))
                if step % steps_per_ctrl == 0:
                    action = controller.action(t)
                if action is not None:
                    sim.step(action)
                controller.system_metadata = task.get_sim_metadata()
                task.post_sim_step()

                qpos, qvel = task.data.qpos, task.data.qvel
                pos, quat = probe.pose(qpos)
                robot_xy = qpos[probe.robot_qpos : probe.robot_qpos + 2]
                min_pos_error = min(min_pos_error, probe.pos_error(pos))
                min_upright_error = min(min_upright_error, probe.upright_error(quat))
                min_yaw_error = min(min_yaw_error, probe.yaw_error_deg(quat))
                max_tilt = max(max_tilt, tilt_rad(quat))
                object_path += float(np.linalg.norm(pos[:2] - prev_obj_xy))
                robot_path += float(np.linalg.norm(robot_xy - prev_robot_xy))
                prev_obj_xy, prev_robot_xy = pos[:2].copy(), robot_xy.copy()

                if not reached and paper_success(pos, quat, qvel):
                    reached, time_reached = True, t
                if not posed and pose_success(pos, quat, qvel):
                    posed, time_posed = True, t
                if not task_success and check_success is not None and check_success(task.sim_model, task.data, task.config):
                    task_success, time_task_success = True, t
                if check_failure is not None and check_failure(task.sim_model, task.data, task.config):
                    task_failure = True
                if not fell and probe.fall_height is not None and qpos[probe.robot_qpos + 2] <= probe.fall_height:
                    fell, time_fell = True, t

                if cfg.stop_on_success and (posed if modified else reached):
                    end_reason = "success"
                    break
                if fell and cfg.stop_on_failure:
                    end_reason = "fell"
                    break

            linear, angular = probe.speeds(task.data.qvel)
            move, upright = task_type == "move", task_type == "upright"
            writer.writerow(
                {
                    "task": task_name,
                    "task_type": task_type,
                    "robot": robot_of(task_name),
                    "episode": episode,
                    "seed": seed,
                    "reward": "modified" if modified else "paper",
                    "object_joint": probe.object_joint,
                    "object_mass_kg": _fmt(probe.object_mass),
                    "paper_success": int(reached),
                    "time_to_paper_success_s": _fmt(time_reached),
                    "pose_success": _fmt(int(posed) if move else None),
                    "time_to_pose_success_s": _fmt(time_posed),
                    "task_success": int(task_success),
                    "time_to_task_success_s": _fmt(time_task_success),
                    "robot_fell": int(fell),
                    "time_fell_s": _fmt(time_fell),
                    "task_failure": int(task_failure),
                    "end_reason": end_reason,
                    "sim_time_s": _fmt(t),
                    "wall_time_s": _fmt(time.perf_counter() - start_wall),
                    "goal_x": _fmt(probe.goal[0] if move else None),
                    "goal_y": _fmt(probe.goal[1] if move else None),
                    "goal_z": _fmt(probe.goal[2] if move else None),
                    "initial_pos_error_m": _fmt(initial_pos_error if move else None),
                    "final_pos_error_m": _fmt(probe.pos_error(pos) if move else None),
                    "final_pos_error_xy_m": _fmt(np.linalg.norm(pos[:2] - probe.goal[:2]) if move else None),
                    "min_pos_error_m": _fmt(min_pos_error if move else None),
                    "goal_yaw_deg": _fmt(np.degrees(probe.goal_yaw) if move else None),
                    "initial_yaw_error_deg": _fmt(initial_yaw_error if move else None),
                    "final_yaw_error_deg": _fmt(probe.yaw_error_deg(quat) if move else None),
                    "min_yaw_error_deg": _fmt(min_yaw_error if move else None),
                    "final_rotation_error_deg": _fmt(probe.rotation_error_deg(quat) if move else None),
                    "initial_upright_error_deg": _fmt(np.degrees(initial_upright_error) if upright else None),
                    "final_upright_error_deg": _fmt(np.degrees(probe.upright_error(quat)) if upright else None),
                    "min_upright_error_deg": _fmt(np.degrees(min_upright_error) if upright else None),
                    "final_object_speed_m_s": _fmt(linear),
                    "final_object_angular_speed_rad_s": _fmt(angular),
                    "final_object_yaw_deg": _fmt(np.degrees(yaw_rad(quat))),
                    "final_object_tilt_deg": _fmt(np.degrees(tilt_rad(quat))),
                    "max_object_tilt_deg": _fmt(np.degrees(max_tilt)),
                    "object_path_length_m": _fmt(object_path),
                    "robot_path_length_m": _fmt(robot_path),
                    "mean_best_reward": _fmt(np.mean(rewards) if rewards else None),
                }
            )
            f.flush()
            print(f"[{task_name}] episode {episode + 1}/{cfg.episodes}: {end_reason} at {t:.1f}s, "
                  f"wall {time.perf_counter() - start_wall:.0f}s", flush=True)
    return len(todo)


def _fmt(value) -> str:
    """CSV cell: empty for None/NaN, else the number rounded to 4 decimals."""
    if value is None:
        return ""
    value = float(value)
    return "" if np.isnan(value) else f"{value:.4f}".rstrip("0").rstrip(".")


def _run_task_worker(task_name: str, cfg: BenchmarkConfig, csv_path: str, done: set[int]) -> tuple[str, int]:
    return task_name, run_task(task_name, cfg, Path(csv_path), done)


# ---------------------------------------------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------------------------------------------


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _done_episodes(path: Path, episodes: int, seed_offset: int) -> set[int]:
    return {
        int(row["episode"])
        for row in _read_rows(path)
        if int(row["episode"]) < episodes and int(row["seed"]) == seed_offset + int(row["episode"])
    }


def _values(rows: list[dict[str, str]], column: str) -> np.ndarray:
    return np.array([float(row[column]) for row in rows if row.get(column, "") != ""])


def _stat(values: np.ndarray, fn) -> str:
    return _fmt(fn(values) if values.size else None)


def summarize(output_dir: Path, tasks: list[str]) -> None:
    """Merge the given tasks' CSVs into results.csv and write per-task aggregates to summary.csv."""
    task_files = [output_dir / "tasks" / f"{task_name}.csv" for task_name in tasks]
    all_rows = [row for path in task_files for row in _read_rows(path)]
    if not all_rows:
        print("No results yet.")
        return

    with open(output_dir / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    summary_columns = [
        "task",
        "task_type",
        "reward",
        "episodes",
        "paper_success_rate",
        "time_to_paper_success_mean_s",
        "time_to_paper_success_std_s",
        "pose_success_rate",
        "time_to_pose_success_mean_s",
        "task_success_rate",
        "fall_rate",
        "final_pos_error_mean_m",
        "final_pos_error_median_m",
        "final_yaw_error_mean_deg",
        "final_rotation_error_mean_deg",
        "final_upright_error_mean_deg",
        "final_object_tilt_mean_deg",
        "wall_time_mean_s",
    ]
    summary = []
    for task_name in dict.fromkeys(row["task"] for row in all_rows):
        rows = [row for row in all_rows if row["task"] == task_name]
        time_to_success = _values(rows, "time_to_paper_success_s")
        summary.append(
            {
                "task": task_name,
                "task_type": rows[0].get("task_type", ""),
                "reward": rows[0].get("reward", ""),
                "episodes": len(rows),
                "paper_success_rate": _stat(_values(rows, "paper_success"), np.mean),
                "time_to_paper_success_mean_s": _stat(time_to_success, np.mean),
                "time_to_paper_success_std_s": _stat(time_to_success, np.std),
                "pose_success_rate": _stat(_values(rows, "pose_success"), np.mean),
                "time_to_pose_success_mean_s": _stat(_values(rows, "time_to_pose_success_s"), np.mean),
                "task_success_rate": _stat(_values(rows, "task_success"), np.mean),
                "fall_rate": _stat(_values(rows, "robot_fell"), np.mean),
                "final_pos_error_mean_m": _stat(_values(rows, "final_pos_error_m"), np.mean),
                "final_pos_error_median_m": _stat(_values(rows, "final_pos_error_m"), np.median),
                "final_yaw_error_mean_deg": _stat(_values(rows, "final_yaw_error_deg"), np.mean),
                "final_rotation_error_mean_deg": _stat(_values(rows, "final_rotation_error_deg"), np.mean),
                "final_upright_error_mean_deg": _stat(_values(rows, "final_upright_error_deg"), np.mean),
                "final_object_tilt_mean_deg": _stat(_values(rows, "final_object_tilt_deg"), np.mean),
                "wall_time_mean_s": _stat(_values(rows, "wall_time_s"), np.mean),
            }
        )
    with open(output_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_columns)
        writer.writeheader()
        writer.writerows(summary)
    print(f"Wrote {output_dir / 'results.csv'} ({len(all_rows)} episodes) and {output_dir / 'summary.csv'}")


# ---------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------


def main(cfg: BenchmarkConfig) -> None:
    output_dir = Path(cfg.output_dir) / ("modified_reward" if cfg.modified_reward else "paper_reward")
    (output_dir / "tasks").mkdir(parents=True, exist_ok=True)
    tasks = list(cfg.tasks) or list(MODIFIED_REWARD_TASKS)
    if cfg.summarize_only:
        summarize(output_dir, tasks)
        return

    from judo.tasks import get_registered_tasks

    import sumo.tasks  # noqa: F401 -- register all sumo tasks

    unknown = [t for t in tasks if t not in get_registered_tasks()]
    if unknown:
        raise SystemExit(f"Unknown task(s): {', '.join(unknown)}")
    if cfg.modified_reward:
        plain = [t for t in tasks if t not in MODIFIED_REWARD_TASKS]
        if plain:
            print(f"Note: {', '.join(plain)} have no modified reward and run with their paper reward.")
    other = [t for t in tasks if task_type_of(t) == "other"]
    if other:
        print(f"Note: {', '.join(other)} are not Move/Upright tasks; their paper_success column stays 0.")

    jobs = []
    for task_name in tasks:
        csv_path = output_dir / "tasks" / f"{task_name}.csv"
        done = _done_episodes(csv_path, cfg.episodes, cfg.seed_offset)
        if len(done) < cfg.episodes:
            jobs.append((task_name, csv_path, done))
        print(f"{task_name}: {len(done)}/{cfg.episodes} episodes already done")

    start = time.perf_counter()
    try:
        if cfg.workers <= 1:
            for task_name, csv_path, done in jobs:
                run_task(task_name, cfg, csv_path, done)
        else:
            # Spawn, not fork: the simulators and rollout backends hold native threads.
            with ProcessPoolExecutor(max_workers=cfg.workers, mp_context=mp.get_context("spawn")) as pool:
                futures = [pool.submit(_run_task_worker, t, cfg, str(p), d) for t, p, d in jobs]
                for future in as_completed(futures):
                    task_name, count = future.result()
                    print(f"[{task_name}] finished {count} episodes")
    finally:
        summarize(output_dir, tasks)
        print(f"Total wall time: {(time.perf_counter() - start) / 60:.1f} min")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main(tyro.cli(BenchmarkConfig))
