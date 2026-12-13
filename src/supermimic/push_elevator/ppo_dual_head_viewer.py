"""Detached switch markers and diagnostics for Go2 dual-head PPO."""

import mujoco
import numpy as np

from . import ppo_dual_head as ppo
from .dual_head_task import MANI_HEAD, MANI_TASK
from .mani_rsi import RESET_NAMES
from .ppo_climbing_viewer import ClimbingView, play_policy, report
from .unilab.feet import go2_feet_world


class DualHeadView(ClimbingView):
    def __init__(self, env):
        super().__init__(env)
        if env.task.reset_kind[0] == 0:
            self.camera.distance = 2.15

    def draw_regions(self, scene, row=0):
        super().draw_regions(scene, row)
        task = self.env.task
        goal = task.approach_goals[task.key_index[row]].numpy()
        axis = np.array([np.cos(goal[2]), np.sin(goal[2])])
        if not task.task_fixed:
            self.draw_switch_boundary(scene, goal, axis)
        head = int(task.active_head[row])
        color = (0.89, 0.29, 0.99, 1.0) if head == MANI_HEAD else (0.08, 0.72, 1.0, 1.0)
        base = self.data.qpos[:3] + np.r_[-0.12 * axis, 0.22]
        marker = self.geometry(
            scene,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.full(3, 0.014),
            base,
            np.eye(3).ravel(),
            color,
        )
        if marker is not None:
            label = "MANI" if head == MANI_HEAD else "LOCO"
            marker.label = f"HEAD: {label}" if task.task_fixed else label
            if isinstance(task, ppo.ManiRSITask):
                kind = RESET_NAMES[int(task.reset_kind[row])]
                status = (
                    "pressed" if task.pressed[row] else "ready" if task.attempt[row] else "brace"
                )
                marker.label = f"{label} {kind} {status} {float(task.hold[row]) * task.dt:.2f}s"

    def draw_switch_boundary(self, scene, goal, axis):
        cfg = self.env.task.head_switch
        side = np.array([-axis[1], axis[0]]) * cfg["lateral_tolerance"]
        entry = goal[:2] - cfg["approach_distance"] * axis
        end = self.origin[:2] - cfg["minimum_toe_setback"] * axis
        a, b = np.r_[entry - side, 0.012], np.r_[entry + side, 0.012]
        c, d = np.r_[end - side, 0.012], np.r_[end + side, 0.012]
        kind = mujoco.mjtGeom.mjGEOM_CAPSULE
        for start, stop, alpha in ((a, b, 1.0), (a, c, 0.55), (b, d, 0.55)):
            geom = self.geometry(
                scene, kind, np.full(3, 0.004), start, np.eye(3).ravel(), (0.08, 0.72, 1.0, alpha)
            )
            if geom is not None:
                mujoco.mjv_connector(geom, kind, 0.004, start, stop)


def report_step(env, step, actor, row=0):
    task = env.task
    state = task.pose_state()
    feet, _ = go2_feet_world(state)
    geo = task.switch_geometry(state, feet)
    active = int(task.active_head[row])
    std = actor.exploration_std()
    std_rad = (
        [None, float((std * task.targets.scale).mean())]
        if ppo.independent_mani(task)
        else (std * ppo.physical_action_scales(task)).mean(-1).tolist()
    )
    switched = bool(task.head_switched[row])
    state_report = {
        **report(env, step, actor, row),
        "task": "MANI" if int(task.task_mode[row]) == MANI_TASK else "LOCO",
        "active_head": "MANI" if active == MANI_HEAD else "LOCO",
        "distance_to_switch_m": max(
            0.0, float(geo.remaining[row]) - task.head_switch["approach_distance"]
        ),
        "yaw_error_deg": float(geo.yaw_error[row].rad2deg()),
        "lateral_error_m": float(geo.lateral_error[row]),
        "front_clearance_m": geo.front_clearance[row].tolist(),
        "head_switch_count": int(switched),
        "direct_mani": bool(task.direct_mani[row]),
        "time_since_switch_s": float(task.time_since_switch[row]) if switched else None,
        "loco_action_std_rad": std_rad[0],
        "mani_action_std_rad": std_rad[1],
    }
    if task.task_fixed:
        state_report.pop("distance_to_switch_m")
        state_report["head_routing"] = "task_fixed"
        state_report["toe_setback_m"] = float(geo.toe_setback[row])
        state_report["brace_stage"] = (
            "stable"
            if state_report["brace_hold_s"] >= task.hold_steps * task.dt
            else "contact"
            if any(f > 0.1 for f in state_report["front_normal_force_n"])
            else "approach"
        )
    if isinstance(task, ppo.ManiRSITask):
        state_report.update(
            reset_type=RESET_NAMES[int(task.reset_kind[row])],
            brace_ready=bool(task.attempt[row]),
            press_attempt=bool(task.press_attempt[row]),
            press_detected=bool(task.pressed[row]),
            button_mm=float(task.displacement[row, 0]) * 1000,
        )
    if isinstance(task, ppo.ButtonTask) and task.guided:
        state_report.update(
            button_attempt=bool(task.attempt[row]),
            press_detected=bool(task.pressed[row]),
            release_rebrace=bool(task.recovered[row]),
            button_mm=float(task.displacement[row, 0]) * 1000,
            disqualified=bool(
                task.wrong[row] | task.collision_latched[row] | task.episode_fall[row]
            ),
        )
    return state_report


def play(args, cfg, payload):
    return play_policy(
        args,
        cfg,
        payload,
        view_cls=DualHeadView,
        report_step=report_step,
        build=ppo.build_env,
        load=ppo.load_policy,
        vector_cls=ppo.DualHeadVector,
    )
