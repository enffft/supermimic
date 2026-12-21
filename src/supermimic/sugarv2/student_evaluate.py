"""Assisted closed-loop Student evaluation and paired Teacher diagnostics."""

import json
from pathlib import Path
from time import sleep

import mujoco
import numpy as np
import torch

from supermimic.kinematics.rotations import heading_yaw, wrap_to_pi
from supermimic.sugarv2.ball_teacher import BALL, QD, TCP, WHEELS
from supermimic.sugarv2.dynamic_execution import TORQUE_INDICES, compose_motor23
from supermimic.sugarv2.dynamic_reference import DT
from supermimic.sugarv2.dynamic_train import from_index
from supermimic.sugarv2.student_bc import PHASES
from supermimic.sugarv2.student_disturbance import motor_units
from supermimic.sugarv2.student_fit import load_student
from supermimic.sugarv2.student_physics import StudentLane
from supermimic.sugarv2.student_rollout import (
    Demonstrations,
    emit_episode,
    read_record,
    rollout,
    summarize,
)
from tools.ball_collection.batch_generate import scene_fingerprint


def rms(values):
    return float(np.sqrt(np.mean(values**2, dtype=np.float64))) if values.size else None


def physical_metrics(trace, spec, basket):
    state = trace["next_state"]
    motor = trace["motor23"][:, :22] * spec.motor_scale.numpy() + spec.motor_center.numpy()
    velocity = state[:, QD]
    placed = trace["event"][:, 3].astype(bool)
    release = trace["assist"][:, 2].astype(bool)
    return {
        "joint_target_rate_rms_rad_s": rms(np.diff(motor[:, TORQUE_INDICES], axis=0) / DT),
        "joint_acceleration_rms_rad_s2": rms(np.diff(velocity[:, TORQUE_INDICES], axis=0) / DT),
        "wheel_target_acceleration_rms_rad_s2": rms(np.diff(motor[:, WHEELS], axis=0) / DT),
        "lateral_slip_rms_m_s": rms(trace["wheel_slip"][trace["wheel_contact"].astype(bool)]),
        "placement_error_m": np.linalg.norm(
            state[placed, BALL][:, :2] - basket[:2], axis=-1
        ).tolist(),
        "release_error_m": np.linalg.norm(
            trace["state"][release, BALL][:, :2] - basket[:2], axis=-1
        ).tolist(),
    }


def survival_metrics(trace):
    """Compare fall survival with the trajectory timing diagnostic reported separately."""
    falls = np.flatnonzero(trace["event"][:, 0])
    survival = {
        f"survived_{seconds}s": bool(not (len(falls) and falls[0] < round(seconds / DT)))
        if len(trace["event"]) >= round(seconds / DT) or len(falls) or trace["event"][:, 4].any()
        else None
        for seconds in (1, 3, 5)
    }
    survival["fall_time_s"] = float((falls[0] + 1) * DT) if len(falls) else None
    state = trace["next_state"]
    survival["first_5s_max_tilt_deg"] = float(
        np.rad2deg(
            2 * np.arcsin(np.linalg.norm(state[: round(5 / DT), 4:6], axis=-1).clip(0.0, 1.0))
        ).max()
    )
    return survival


def paired_motion(student, teacher, spec):
    """Short comparisons at equal physical time, before either target switches."""
    medians = {}
    n = min(len(student["state"]), len(teacher["state"]))
    for seconds in (1, 3, 5):
        length = min(n, round(seconds / DT))
        mask = student["task"][:length] == teacher["task"][:length]
        student_state, teacher_state = (
            student["state"][:length][mask],
            teacher["state"][:length][mask],
        )
        yaw = yaw_error(student_state, teacher_state)
        diff = (
            student["motor23"][:length][mask] - teacher["motor23"][:length][mask]
        ) * motor_units(spec).numpy()
        medians[f"within_{seconds}s"] = {
            "frames": int(mask.sum()),
            "yaw_rms_rad": rms(yaw),
            "leg_motor_rms_rad": rms(diff[:, TORQUE_INDICES[:12]]),
            "wheel_motor_rms_rad_s": rms(diff[:, WHEELS]),
        }
    return medians


def yaw_error(student, teacher):
    s, t = torch.from_numpy(student[..., 3:7]), torch.from_numpy(teacher[..., 3:7])
    return wrap_to_pi(heading_yaw(s) - heading_yaw(t)).numpy()


def first_divergence(student, teacher, spec):
    """First five consecutive paired frames with a 10 cm base or 6 cm TCP error."""
    n = min(len(student["state"]), len(teacher["state"]))
    s, t = student["state"][:n], teacher["state"][:n]
    base = np.linalg.norm(s[:, :3] - t[:, :3], axis=-1)
    tcp = np.linalg.norm(s[:, TCP] - t[:, TCP], axis=-1)
    tasks_differ = student["task"][:n] != teacher["task"][:n]
    distant = (base > 0.10) | (tcp > 0.06) | tasks_differ
    starts = (
        np.flatnonzero(
            np.convolve(distant.astype(np.int8), np.ones(5, dtype=np.int8), mode="valid") == 5
        )
        if n >= 5
        else []
    )
    if not len(starts):
        return None
    i = int(starts[0])
    diff = (student["motor23"][i, :-1] - teacher["motor23"][i, :-1]) * spec.motor_scale.numpy()
    components = student["exec41"][i] - teacher["exec41"][i]
    return {
        "time_s": round(i * DT, 3),
        "step": i,
        "student_phase": PHASES[student["phase"][i]],
        "teacher_phase": PHASES[teacher["phase"][i]],
        "student_task": int(student["task"][i]),
        "teacher_task": int(teacher["task"][i]),
        "base_xyz_m": (s[i, :3] - t[i, :3]).tolist(),
        "tcp_xyz_m": (s[i, TCP] - t[i, TCP]).tolist(),
        "base_m": float(base[i]),
        "tcp_m": float(tcp[i]),
        "ball_m": float(np.linalg.norm(s[i, BALL] - t[i, BALL])),
        "binary_contacts_student": s[i, 70:72].tolist(),
        "binary_contacts_teacher": t[i, 70:72].tolist(),
        "leg_target_rms_rad": rms(diff[list(TORQUE_INDICES[:12])]),
        "arm_target_rms_rad": rms(diff[16:22]),
        "wheel_target_rms_rad_s": rms(diff[list(WHEELS)]),
        "jaw_target_error_m": float(abs(components[22])),
        "torque_rms_nm": rms(components[23:]),
        "action_leg_rms_rad": rms(components[list(TORQUE_INDICES[:12])]),
        "action_wheel_rms_rad_s": rms(components[list(WHEELS)]),
        "action_arm_rms_rad": rms(components[16:22]),
        "base_yaw_error_rad": float(yaw_error(s[i], t[i])),
        "triggered_by": {
            "base": bool(base[i] > 0.1),
            "tcp": bool(tcp[i] > 0.06),
            "task": bool(tasks_differ[i]),
        },
    }


def cases(args):
    if args.demo_test:
        if args.bank or args.reference:
            raise ValueError("--demo-test already selects the independent test split")
        with (args.demo_test / "episodes.jsonl").open() as stream:
            return [row for row in map(json.loads, stream) if row["split"] == "test"]
    paths = [path for bank in args.bank for path in from_index(bank)]
    if args.reference:
        paths = [path for path in paths if path.name == args.reference]
    rows = []
    for i, path in enumerate(paths):
        row = read_record(path)
        rows.append(
            {
                "path": str(path),
                "reference": row["id"],
                "episode_id": i,
                "layout": scene_fingerprint(row["scene"]),
                "split": "external",
            }
        )
    return rows


def replay_student(lane, student, spec, steps, viewer):
    hidden = None
    device = student.obs_center.device

    def command(lane, state, obs):
        nonlocal hidden
        prediction, hidden = student(obs[:, None].to(device), hidden)
        execution = student.project(prediction[:, 0]).cpu()
        return compose_motor23(execution, spec), execution

    if not viewer:
        return rollout(lane, command, steps)[0]

    return view_rollout(lane, command, steps, title="M1 CoMotive Student")[0]


def view_rollout(lane, command, steps, *, title, pd=False, post_step=None):
    # Keep the GL context and MuJoCo renderer on the calling thread. Closing
    # launch_passive can race native viewer teardown at interpreter exit.
    import glfw

    if not glfw.init():
        raise RuntimeError("Could not initialize GLFW. Run evaluate for headless playback.")
    window = None
    context = None
    try:
        window = glfw.create_window(1100, 750, title, None, None)
        if window is None:
            raise RuntimeError("Could not create the MuJoCo viewer window")
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        model, display = lane.model, mujoco.MjData(lane.model)
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        scene = mujoco.MjvScene(model, maxgeom=2000)
        camera, options = mujoco.MjvCamera(), mujoco.MjvOption()
        camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        camera.trackbodyid = model.body("robot/BASE_LINK").id
        camera.distance, camera.azimuth, camera.elevation = 3.0, 135.0, -25.0

        def zoom(window, x, y):
            mujoco.mjv_moveCamera(
                model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.05 * y, scene, camera
            )

        glfw.set_scroll_callback(window, zoom)

        def render(lane):
            glfw.poll_events()
            if (
                glfw.window_should_close(window)
                or glfw.get_key(window, glfw.KEY_ESCAPE) == glfw.PRESS
            ):
                return False
            display.qpos[:] = lane.qpos[0].numpy()
            display.qvel[:] = lane.qvel[0].numpy()
            mujoco.mj_forward(model, display)
            mujoco.mjv_updateScene(
                model, display, options, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene
            )
            width, height = glfw.get_framebuffer_size(window)
            mujoco.mjr_render(mujoco.MjrRect(0, 0, width, height), scene, context)
            glfw.swap_buffers(window)
            sleep(DT)
            return True

        return rollout(lane, command, steps, render=render, pd=pd, post_step=post_step)
    finally:
        if context is not None:
            context.free()
        if window is not None:
            glfw.destroy_window(window)
        glfw.terminate()


def evaluate(args):
    torch.set_num_threads(1)
    selected = cases(args)
    if not selected or (args.viewer and len(selected) != 1):
        raise ValueError("Select at least one scene and exactly one for --viewer")
    teacher = Demonstrations(args.teacher, args.device) if args.teacher else None
    teacher_indices = {}
    if getattr(args, "teacher_results", None):
        original = json.loads((args.teacher_results / "results.json").read_text())
        if not original["assist_hold"]:
            raise ValueError("Expected assisted Teacher evaluations")
        teacher_indices = {row["reference"]: i for i, row in enumerate(original["scenes"])}
    student, metadata, spec = load_student(args.checkpoint, "cpu")
    student = student.to(args.device)
    layouts = metadata.get("layout_splits", {})
    if args.command == "evaluate":
        for row in selected:
            assigned = layouts.get(row["layout"])
            expected = "test" if args.demo_test else None
            if layouts and assigned != expected:
                raise ValueError(
                    f"Evaluation layout has an unexpected Student data split: {row['reference']}"
                )
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for offset in range(0, len(selected), args.batch):
        selected_batch = selected[offset : offset + args.batch]
        paths = [Path(row["path"]) for row in selected_batch]
        records = [read_record(path) for path in paths]
        if teacher:
            lane = teacher.open(paths, args.output / "teacher.xml", args.cpus)
            try:
                teacher_trace, _ = rollout(
                    lane, lambda lane, state, obs: teacher.command(lane, state), args.steps
                )
                teacher_spec = lane.bank.execution_spec
            finally:
                lane.close()
        lane = StudentLane(paths, records, metadata, spec, args.output / "student.xml", args.cpus)
        try:
            student_trace = replay_student(lane, student, spec, args.steps, args.viewer)
        finally:
            lane.close()
        for i, (row, record) in enumerate(zip(selected_batch, records, strict=True)):
            basket = np.asarray(record["scene"]["basket_pose"][:3])
            result = {
                "reference": row["reference"],
                "layout": row["layout"],
                "ball_count": len(record["scene"]["balls"]),
            }
            expert = None
            if teacher:
                expert = teacher_trace.episode(i)
                result["teacher"] = {
                    **summarize(expert),
                    **physical_metrics(expert, teacher_spec, basket),
                }
            imitation = student_trace.episode(i)
            result["student"] = {
                **summarize(imitation),
                **physical_metrics(imitation, spec, basket),
                **survival_metrics(imitation),
            }
            if args.demo_test and expert is None:
                with np.load(
                    args.demo_test / f"{row['episode_id']:05d}.npz", allow_pickle=False
                ) as source:
                    expert = {key: source[key] for key in source.files}
                result["teacher"] = {**summarize(expert), **physical_metrics(expert, spec, basket)}
            if teacher_indices:
                index = teacher_indices[row["reference"]]
                with np.load(
                    args.teacher_results / "teacher" / f"{index:05d}.npz", allow_pickle=False
                ) as source:
                    if str(source["layout"]) != row["layout"]:
                        raise ValueError("Archived Teacher layout differs from Student scenario")
                    expert = {key: source[key] for key in source.files}
                result["teacher"] = {**summarize(expert), **physical_metrics(expert, spec, basket)}
            if expert is not None:
                result["teacher"].update(survival_metrics(expert))
                result["paired_short_motion"] = paired_motion(imitation, expert, spec)
                result["first_divergence"] = first_divergence(imitation, expert, spec)
            if args.save_traces:
                for policy, trace in (
                    ("teacher", expert if not teacher_indices else None),
                    ("student", imitation),
                ):
                    if trace is not None:
                        directory = args.output / policy
                        directory.mkdir(exist_ok=True)
                        emit_episode(directory, row, trace)
            results.append(result)
        print(json.dumps({"scenes": len(results), "total": len(selected)}), flush=True)
    (args.output / "results.json").write_text(
        json.dumps({"assist_hold": True, "steps": args.steps, "scenes": results}, indent=2) + "\n"
    )
