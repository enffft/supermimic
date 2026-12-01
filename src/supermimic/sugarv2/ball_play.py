"""Replay a ball teacher or compare teacher and student on a held-out segment."""

from __future__ import annotations

import argparse
from pathlib import Path
from queue import SimpleQueue
from time import monotonic, sleep

import mujoco
import numpy as np
import torch

from supermimic.sugarv2.ball_distill import Student, student_action
from supermimic.sugarv2.ball_teacher import Teacher, TeacherTask, evaluate, reference_split, teacher_action


@torch.no_grad()
def record(task, policy, action_fn, case_index):
    poses = []

    def save_frame(env):
        poses.append(env.sim.data.qpos[case_index].cpu().numpy().copy())

    case = evaluate(task, policy, action_fn=action_fn, observe=save_frame)["cases"][case_index]
    frame_count = round(case["duration_s"] / task.env.step_dt) + 1
    return np.stack(poses[:frame_count]), case


def outcome(case):
    if case["stable_placed"]:
        return "Stable placement"
    if case["placed"]:
        return "Ball in basket at episode end"
    if case["ball_dropped"]:
        return "Dropped during transport"
    if case["fallen"]:
        return "Robot fell"
    if case.get("assisted_legal_release"):
        return "Released at basket"
    if case["grasped"]:
        return "Grasped without placement"
    return "No confirmed grasp"


def play(model, recordings, dt, speed, assist):
    import glfw
    from mujoco import viewer

    keys = SimpleQueue()
    data = mujoco.MjData(model)
    data.qpos[:] = recordings[0][1][0]
    selected = 0
    elapsed = 0.
    paused = False
    compare = len(recordings) == 2
    controls = "F7 Teacher / F8 Student\n" if compare else ""
    with viewer.launch_passive(model, data, key_callback=keys.put,
                               show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            window.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            window.cam.trackbodyid = model.body("robot/BASE_LINK").id
            window.cam.distance = 2.5
            window.cam.elevation = -30.
            window.cam.azimuth = 135.
        last = monotonic()
        while window.is_running():
            now = monotonic()
            if not paused:
                elapsed += (now - last) * speed
            last = now
            while not keys.empty():
                key = keys.get()
                if compare and key in (glfw.KEY_F7, glfw.KEY_F8):
                    selected = int(key == glfw.KEY_F8)
                    elapsed = 0.
                elif key == glfw.KEY_R:
                    elapsed = 0.
                elif key == glfw.KEY_SPACE:
                    paused = not paused

            label, poses, case = recordings[selected]
            elapsed %= (len(poses) - 1) * dt + 1.5
            frame = min(int(elapsed / dt), len(poses) - 1)
            with window.lock():
                data.qpos[:] = poses[frame]
                data.time = frame * dt
                mujoco.mj_forward(model, data)
            mode = "Hold assist on" if assist else "Hold assist off"
            status = outcome(case) if frame == len(poses) - 1 else mode
            window.set_texts((
                None, None,
                f"{label}\n{case['reference']}\n{controls}Space Pause / R Restart",
                f"{frame * dt:.2f} / {case['duration_s']:.2f} s\n{status}\n\n",
            ))
            window.sync()
            sleep(.01)
    # The passive GUI releases its OpenGL context on its own thread.
    deadline = monotonic() + 2.
    while window.m is not None and monotonic() < deadline:
        sleep(.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path, help="Run directory containing teacher and student checkpoints")
    source.add_argument("--teacher-checkpoint", type=Path, help="Play a single teacher checkpoint")
    parser.add_argument("--case", default="ep_026/ball_3", help="Held-out reference ID")
    parser.add_argument("--checkpoint", choices=("best", "latest"), default="best")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--unilab-scene", type=Path, help="Replay with the UniLab CPU MuJoCo scene")
    parser.add_argument("--speed", type=float, default=1.)
    parser.add_argument("--assist-hold", action=argparse.BooleanOptionalAction, default=None,
                        help="Use checkpoint hold settings by default")
    parser.add_argument("--headless", action="store_true", help="Print replay results without opening the viewer")
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be finite and positive")

    torch.set_num_threads(1)
    teacher_path = args.teacher_checkpoint or args.run_dir / "teacher" / f"teacher_{args.checkpoint}.pt"
    teacher_checkpoint = torch.load(teacher_path, map_location="cpu", weights_only=True)
    meta = teacher_checkpoint["metadata"]
    policies = [("teacher", Teacher, teacher_checkpoint, teacher_action)]
    if args.run_dir is not None:
        student_path = args.run_dir / "student" / f"student_{args.checkpoint}.pt"
        student_checkpoint = torch.load(student_path, map_location="cpu", weights_only=True)
        fields = ("dataset", "seed", "train_references", "eval_references", "motor_center", "motor_scales")
        if any(meta[key] != student_checkpoint["metadata"][key] for key in fields):
            parser.error("Teacher and student checkpoints use different scenes or motor settings")
        policies.append(("student", Student, student_checkpoint, student_action))
    if args.case not in meta["eval_references"]:
        parser.error(f"Unknown held-out case. Choose from {', '.join(meta['eval_references'])}")
    assist = meta.get("assist_hold", False) if args.assist_hold is None else args.assist_hold
    seed = meta["seed"]
    _, scene, _, _, holdout = reference_split(Path(meta["dataset"]), seed)
    references = {ref.episode: ref for ref in holdout}
    holdout = [references[name] for name in meta["eval_references"]]
    case_index = meta["eval_references"].index(args.case)
    envelope = meta["motor_center"], meta["motor_scales"]
    device, factory = args.device, None
    if args.unilab_scene is not None:
        from supermimic.sugarv2.ball_unilab import UniLabBallEnv

        device = "cpu"

        def factory(task):
            return UniLabBallEnv(task, args.unilab_scene.resolve(), meta.get("collector_cpus")), task.scales

    task = TeacherTask(holdout, scene, device, seed + 1000, len(holdout), envelope,
                       deterministic=True, assist_hold=assist,
                       carry_progress=meta.get("carry_progress_mode", "radial"), environment_factory=factory)
    recordings = []
    try:
        for name, network, checkpoint, action_fn in policies:
            label = f"{name.title()} {checkpoint['iteration']}"
            print(f"Simulating {label} on {args.case} (hold assist {'on' if assist else 'off'})", flush=True)
            policy = network().to(device).eval()
            policy.load_state_dict(checkpoint[name])
            poses, case = record(task, policy, action_fn, case_index)
            recordings.append((label, poses, case))
            print(f"{label} | {outcome(case)} | {case['duration_s']:.2f} s", flush=True)
        model, dt = task.env.sim.mj_model, task.env.step_dt
    finally:
        task.env.close()
    if not args.headless:
        play(model, recordings, dt, args.speed, assist)


if __name__ == "__main__":
    main()
