"""Fixed command tests and closed-loop MuJoCo policy playback."""

import time
from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np
import torch

from ..configuration_bank import TaskKey
from .env import RslGo2Env, make_env
from .train import CheckpointRunner, ppo_config

VELOCITIES = {
    "standing": (0.0, 0.0, 0.0),
    "forward_02": (0.2, 0.0, 0.0),
    "forward_05": (0.5, 0.0, 0.0),
    "forward_08": (0.8, 0.0, 0.0),
    "backward": (-0.3, 0.0, 0.0),
    "left": (0.0, 0.25, 0.0),
    "right": (0.0, -0.25, 0.0),
    "yaw_left": (0.0, 0.0, 0.5),
    "yaw_right": (0.0, 0.0, -0.5),
    "mixed": (0.45, -0.15, 0.4),
}


def load_policy(vector, checkpoint):
    runner = CheckpointRunner(vector, ppo_config(vector))
    runner.restore(checkpoint, evaluation=True)
    return runner.get_inference_policy(device=str(vector.device))


class PlaybackView:
    def __init__(self, env):
        self.env = env
        self.model = env.render_model
        self.data = mujoco.MjData(self.model)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[3] = 0
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth = 133 if env.phase == "loco" else 55
        self.camera.elevation = -16
        self.camera.distance = 2.3

    def snapshot(self, p, v, row):
        # Detached display packet. The authoritative UniLab world evolves by
        # physics throughout the rollout and is never assigned display state.
        self.data.qpos[:] = p[row]
        self.data.qvel[:] = v[row]
        mujoco.mj_forward(self.model, self.data)
        self.camera.lookat[:] = p[row, :3] + np.array((0.23, 0.0, 0.18))


def run_case(policy, vector, seconds, *, video=None, comparisons=1, video_world=0):
    env = vector.unilab
    task = env.task
    frames = []
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    counts = torch.zeros(env.num_envs, device=env.device)
    total, highest = {}, {}
    last = {}
    worst_or_event = (
        "fall",
        "braced",
        "pressed",
        "recovered",
        "wrong",
        "collision",
        "button_triggered",
    )
    mean_names = (
        "velocity_xy_sq",
        "yaw_sq",
        "speed",
        "body_vx",
        "body_vy",
        "body_yaw_rate",
        "slip",
        "saturation",
        "torque_abs",
        "mani_slip",
        "support_force",
        "button_force",
    )
    maxima = ("torque_peak", "button_displacement")
    final_names = ("time_to_brace", "brace_duration")
    closest = torch.full_like(counts, torch.inf)
    video_rows = slice(video_world, min(video_world + comparisons, env.num_envs))
    if task.guided:
        worst_or_event += ("approached", "lifted", "dual_front")
        mean_names += ("approach_yaw_error", "base_position_error", "base_orientation_error")
        maxima += ("brace_hold_duration",)
        final_names += (
            "approach_time",
            "approach_distance_initial",
            "approach_distance_current",
            "approach_progress",
        )
    if video:
        view = PlaybackView(env)
        renderer = mujoco.Renderer(view.model, width=640, height=400)
    else:
        renderer = nullcontext()
    with torch.no_grad(), renderer as visual:
        for step in range(round(seconds / env.step_dt)):
            action = policy(vector.get_observations())
            _, _, done, _ = vector.step(action)
            stats = task.last_stats
            if task.guided:
                closest = torch.where(
                    alive, closest.minimum(stats["approach_distance_current"]), closest
                )
            record = video and step % 2 == 0 and bool(alive[video_rows].any())
            for name in stats.keys() & set(mean_names):
                value = stats[name].float() * alive
                total[name] = total.get(name, 0) + value
            for name in stats.keys() & {*maxima, *worst_or_event}:
                value = stats[name].float() * alive
                highest[name] = torch.maximum(highest.get(name, torch.zeros_like(value)), value)
            for name in stats.keys() & set(final_names):
                value = stats[name]
                last[name] = torch.where(alive, value, last.get(name, torch.zeros_like(value)))
            counts += alive
            alive &= ~done
            if record:
                pos, vel = (x.clone() for x in task.qstate())
                if task.guided:
                    pos[:, :19] = task.current_state[:, :19]
                    vel[:, :18] = task.current_state[:, 19:]
                p, v = pos.cpu().numpy(), vel.cpu().numpy()
                tiles = []
                for row in range(video_rows.start, video_rows.stop):
                    view.snapshot(p, v, row)
                    visual.update_scene(view.data, camera=view.camera, scene_option=view.option)
                    tiles.append(visual.render().copy())
                frames.append(np.concatenate(tiles, axis=1))
    if frames:
        import imageio.v2 as imageio

        video = Path(video)
        video.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(video, frames, fps=round(1 / (env.step_dt * 2)), macro_block_size=1)
    metrics = {name: float((value / counts.clamp_min(1)).mean()) for name, value in total.items()}
    metrics.update(
        {
            name: float(value.mean() if name in worst_or_event else value.max())
            for name, value in highest.items()
        }
    )
    metrics.update({name: float(value.mean()) for name, value in last.items()})
    metrics["xy_velocity_rmse"] = metrics.pop("velocity_xy_sq") ** 0.5
    metrics["yaw_rmse"] = metrics.pop("yaw_sq") ** 0.5
    if "pressed" in highest:
        clean = (highest["fall"] == 0) & (highest["wrong"] == 0) & (highest["collision"] == 0)
        braced = clean & highest["braced"].bool()
        pressed = braced & highest["pressed"].bool()
        recovered = pressed & highest["recovered"].bool()
        metrics.update(
            brace_success=float(braced.float().mean()),
            button_press_success=float(pressed.float().mean()),
            recovery_success=float(recovered.float().mean()),
            full_task_success=float(recovered.float().mean()),
        )
    if task.guided:
        approach = highest["approached"].bool()
        lift = highest["lifted"].bool()
        dual = highest["dual_front"].bool()
        fell = highest["fall"].bool()
        metrics.update(
            approach_success_rate=float(approach.float().mean()),
            lift_rate=float(lift.float().mean()),
            dual_front_contact_rate=float(dual.float().mean()),
            fall_before_approach_rate=float((fell & ~approach).float().mean()),
            fall_during_bracing_rate=float((fell & approach).float().mean()),
            min_goal_distance_mean_m=float(closest.mean()),
            mean_time_to_approach_s=float(last["approach_time"].sum() / approach.sum())
            if approach.any()
            else None,
            no_approach_count=int((~approach & ~braced).sum()),
            no_lift_count=int((approach & ~lift & ~braced).sum()),
            no_dual_support_count=int((approach & lift & ~dual & ~braced).sum()),
            unstable_support_count=int((approach & lift & dual & ~braced).sum()),
            per_world={
                "approached": approach.tolist(),
                "lifted": lift.tolist(),
                "dual_front": dual.tolist(),
                "brace_success": braced.tolist(),
                "fall": fell.tolist(),
                "closest_goal_m": closest.tolist(),
                "approach_time_s": last["approach_time"].tolist(),
                "brace_hold_seconds": highest["brace_hold_duration"].tolist(),
            },
        )
    metrics["number_of_worlds"] = env.num_envs
    metrics["mean_scored_steps"] = float(counts.mean())
    return metrics


def evaluate(
    checkpoint,
    phase,
    *,
    backend="mujoco",
    num_envs=8,
    seconds=5.0,
    video_dir=None,
    comparisons=1,
    selected=None,
    bank_path=None,
    policy_loader=None,
    reset_kind=None,
    video_world=0,
):
    if phase == "loco":
        cases = [
            (name, cmd, None)
            for name, cmd in VELOCITIES.items()
            if selected is None or name == selected
        ]
    else:
        keys = [TaskKey(slope, 1.0, 0.0, "FL") for slope in (30, 40, 50, 60, 70, 80, 90)]
        keys += [TaskKey(90, distance, 0.0, "FL") for distance in (0.90, 0.95, 1.05, 1.10)]
        cases = [(f"{k.slope}deg_{k.distance:.2f}m", None, k) for k in keys]
        if isinstance(selected, TaskKey):
            cases = [(f"{selected.slope}deg_{selected.distance:.2f}m", None, selected)]
    if not cases:
        raise ValueError("No valid evaluation cases selected")
    cases_out = {}
    deviations = {}
    policy = None
    for name, command, key in cases:
        env = make_env(
            backend_type=backend,
            phase=phase,
            fixed_key=key,
            fixed_command=command,
            num_envs=num_envs,
            full_start=True,
            reset_kind=reset_kind,
            force_mani=key is not None,
            visual=bool(video_dir),
            **({"bank_path": bank_path} if bank_path else {}),
        )
        try:
            vector = RslGo2Env(env)
            if policy is None:
                policy = (policy_loader or load_policy)(vector, checkpoint)
            case = run_case(
                policy,
                vector,
                seconds,
                comparisons=comparisons,
                video_world=video_world,
                video=Path(video_dir) / (name + ".mp4") if video_dir else None,
            )
            case.update(
                command=command,
                slope=key.slope if key else None,
                along_surface_m=key.distance if key else None,
            )
            criteria = {"fall_rate": case["fall"] < 0.10}
            if phase == "loco":
                if command == (0.0, 0.0, 0.0):
                    criteria["static_speed"] = case["speed"] < 0.12
                criteria.update(
                    xy_rmse=case["xy_velocity_rmse"] < 0.20, yaw_rmse=case["yaw_rmse"] < 0.20
                )
            else:
                criteria.update(collision=case["collision"] <= 0.10, wrong=case["wrong"] == 0)
                goal = (
                    "brace_success"
                    if phase == "approach_brace"
                    else "braced"
                    if phase == "brace"
                    else "full_task_success"
                )
                criteria[goal] = case[goal] >= (
                    0.80 if phase in ("brace", "approach_brace") else 0.70
                )
            deviations[name] = [term for term, ok in criteria.items() if not ok]
            cases_out[name] = case
        finally:
            env.close()
    return {
        "checkpoint": str(checkpoint),
        "phase": phase,
        "backend": backend,
        "seconds": seconds,
        "reset_kind": reset_kind,
        "cases": cases_out,
        "unmet": deviations,
        "passed": not any(deviations.values()),
    }


def play(checkpoint, phase, key, command, bank_path, *, max_frames=0):
    from mujoco import viewer

    requested = {"phase": phase, "key": key, "command": list(command)}
    changed = True
    reopen = False
    scenes = {}
    policy = None

    def keyboard(code):
        nonlocal changed, reopen
        phase = requested["phase"]
        if code in (49, 50, 51):
            requested["phase"] = ("loco", "brace", "button")[code - 49]
        elif code in (91, 93):
            slope = int(np.clip(requested["key"].slope + (10 if code == 93 else -10), 30, 90))
            k = requested["key"]
            requested["key"] = TaskKey(slope, k.distance, k.lateral, k.leg)
        elif code in (44, 46):
            k = requested["key"]
            distance = round(
                float(np.clip(k.distance + (0.05 if code == 46 else -0.05), 0.9, 1.1)), 2
            )
            requested["key"] = TaskKey(k.slope, distance, k.lateral, k.leg)
        elif code == 32:
            requested["command"] = [0.0, 0.0, 0.0]
        elif code in (87, 83, 65, 68, 81, 69):
            axis, delta = {
                87: (0, 0.1),
                83: (0, -0.1),
                65: (1, 0.05),
                68: (1, -0.05),
                81: (2, 0.1),
                69: (2, -0.1),
            }[code]
            requested["command"][axis] = round(requested["command"][axis] + delta, 2)
        else:
            return
        if requested["phase"] == phase == "loco":
            changed = True
        else:
            reopen = True

    try:
        total_frames = 0
        while True:
            phase, key = requested["phase"], requested["key"]
            scene_key = (phase, key if phase != "loco" else None)
            if scene_key not in scenes:
                scenes[scene_key] = make_env(
                    backend_type="mujoco",
                    num_envs=1,
                    phase=phase,
                    fixed_key=key if phase != "loco" else None,
                    full_start=True,
                    force_mani=phase != "loco",
                    fixed_command=tuple(requested["command"]),
                    bank_path=bank_path,
                    visual=True,
                )
            env = scenes[scene_key]
            env.reset()
            vector = RslGo2Env(env)
            if policy is None:
                policy = load_policy(vector, checkpoint)
            view = PlaybackView(env)
            reopen = False
            print(
                "1/2/3 Loco/Brace/Button, [ ] slope, , . along-surface distance, "
                "W/S A/D Q/E commands, Space zero",
                flush=True,
            )
            with (
                torch.inference_mode(),
                viewer.launch_passive(
                    view.model, view.data, key_callback=keyboard, show_left_ui=False
                ) as window,
            ):
                window.opt.geomgroup[3] = 0
                window.cam.azimuth = 133
                window.cam.elevation = -16
                window.cam.distance = 2.3
                while window.is_running() and not reopen:
                    start = time.monotonic()
                    if changed and phase == "loco":
                        env.task.fixed_command = tuple(requested["command"])
                        env.task._sample_velocity(env.task.rows)
                        env.reset()
                    changed = False
                    _, reward, _, _ = vector.step(policy(vector.get_observations()))
                    with window.lock():
                        view.snapshot(*(x.detach().cpu().numpy() for x in env.task.qstate()), 0)
                        window.cam.lookat[:] = view.camera.lookat
                        if phase != "loco":
                            geom = view.model.geom("cap_0")
                            geom.rgba[:] = (
                                (0.1, 0.75, 0.32, 1)
                                if env.task.target_triggered[0]
                                else (0.16, 0.29, 0.32, 1)
                            )
                    window.sync()
                    total_frames += 1
                    if total_frames % 25 == 1:
                        stats = env.task.last_stats
                        print(
                            f"{phase} slope={key.slope} along_surface={key.distance:.2f} "
                            f"command={requested['command']} reward={float(reward[0]):.4f} "
                            + " ".join(
                                f"{k}={float(stats[k][0]):.3f}"
                                for k in ("braced", "pressed", "recovered", "wrong")
                                if k in stats
                            ),
                            flush=True,
                        )
                    if max_frames and total_frames >= max_frames:
                        return
                    time.sleep(max(0.0, env.step_dt - (time.monotonic() - start)))
            if not reopen:
                return
    finally:
        for env in scenes.values():
            env.close()
