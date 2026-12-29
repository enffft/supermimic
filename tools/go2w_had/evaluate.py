"""Evaluate new HAD or V9 actors with unmodified MJLab dynamics."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.nn.functional import normalize

from .env import make_mjlab
from .physics import Go2WState
from .policy import HISTORY, Actor, actor_frame, append
from .reference_tracking import ReferenceTracking, horizontal_velocity, motion_features

SPEEDS = (-0.4, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.4)
WHEEL_BODIES = tuple(f"{leg}_wheel_link" for leg in ("FL", "FR", "RL", "RR"))
OBS_WIDTHS = (3, 3, 12, 12, 4, 16, 3)
KEY_METRICS = (
    "mean_vy_m_s",
    "bias_vy_m_s",
    "rmse_vy_m_s",
    "rmse_vx_m_s",
    "rmse_wz_rad_s",
    "roll_rms_rad",
    "pitch_rms_rad",
    "mean_lift_mm",
    "peak_lift_mm",
    "alternations_hz",
    "diagonal_fraction",
    "diagonal_mean_ms",
    "diagonal_max_ms",
    "joint_rmse_rad",
    "joint_rate_rmse_rad_s",
    "axial_slip_m_s",
    "joint_jitter_rad_s2",
    "action_rate_rms",
    "terminal_stop_speed_m_s",
)


def rms(array):
    return float(np.sqrt(np.mean(np.square(array))))


def axial_at_support(axis, velocity, omega):
    z = axis[..., 2:3]
    up = axis.new_tensor((0.0, 0.0, 1.0))
    tangent = normalize(axis - z * up, dim=-1)
    radial = normalize(up - z * axis, dim=-1)
    offset = -0.086 * radial - 0.026 * z.sign() * axis
    return ((velocity + torch.linalg.cross(omega, offset)) * tangent).sum(-1)


def phase_error(bank, tick, motion):
    if not len(motion):
        return None, None
    idx = bank.id_from_tick[tick]
    period = bank.periods[tick]
    # Evaluate full, non-overlapping physical windows, with one phase per
    # window, to report error in joint units without duplicating frames.
    features = torch.as_tensor(motion, device=bank.device, dtype=torch.float32)
    joint_errors, rate_errors = [], []
    for start in range(0, len(motion) - period + 1, period):
        actual = features[start : start + period]
        padding = actual[:1].expand(bank.history - period, -1)
        history = torch.cat((padding, actual), 0).unsqueeze(0)
        ids = torch.tensor([idx], device=bank.device)
        count = torch.tensor([period], device=bank.device)
        _, expert, _ = bank.match(history, ids, count)
        error = actual[:, :12] - expert[0, -period:, :12]
        joint_errors.append(error)
        rate_errors.append(error.diff(dim=0) / bank.dt)
    if not joint_errors:
        return None, None
    return (
        torch.cat(joint_errors).square().mean().sqrt().item(),
        torch.cat(rate_errors).square().mean().sqrt().item(),
    )


def measures(trace, bank, speed, start, stop, end, failure, trial, policy, source):
    used = slice(start, min(stop, end))
    dt = bank.dt
    row = dict(
        policy=policy,
        source=source,
        speed=speed,
        trial=trial,
        steady_seconds=max(0, min(stop, end) - start) * dt,
        fall=bool(failure[0]),
        collision=bool(failure[1]),
        early_stop=bool(end < len(trace["velocity"])),
        failure_time_seconds=end * dt if end < len(trace["velocity"]) else None,
    )
    row.update(dict.fromkeys(KEY_METRICS))
    velocity = trace["velocity"][used]
    if not len(velocity):
        return row
    contacts = trace["contact"][used]
    code = contacts.astype(np.int8) @ np.array([1, 2, 4, 8])
    edges = np.r_[0, np.flatnonzero(np.diff(code)) + 1, len(code)]
    stable = [
        (code[a], b - a) for a, b in zip(edges[:-1], edges[1:]) if b - a >= 2 and code[a] in (6, 9)
    ]
    alternations = sum(a[0] != b[0] for a, b in zip(stable, stable[1:]))
    rotations = Rotation.from_quat(trace["pose"][used, 3:7], scalar_first=True).as_euler("xyz")
    lift = trace["lift"][used].clip(min=0)
    motion = trace["motion"][used]
    qerr, derr = phase_error(bank, round(speed * 100), motion)
    row.update(
        mean_vy_m_s=float(velocity[:, 1].mean()),
        bias_vy_m_s=float(velocity[:, 1].mean() - speed),
        rmse_vy_m_s=rms(velocity[:, 1] - speed),
        rmse_vx_m_s=rms(velocity[:, 0]),
        rmse_wz_rad_s=rms(velocity[:, 2]),
        roll_rms_rad=rms(rotations[:, 0]),
        pitch_rms_rad=rms(rotations[:, 1]),
        peak_lift_mm=float(lift.max() * 1000),
        mean_lift_mm=float(lift.max(-1).mean() * 1000),
        alternations_hz=alternations / (len(code) * dt),
        diagonal_fraction=float(np.isin(code, (6, 9)).mean()),
        diagonal_mean_ms=float(np.mean([length for _, length in stable]) * dt * 1000)
        if stable
        else 0.0,
        diagonal_max_ms=max((length for _, length in stable), default=0) * dt * 1000,
        joint_rmse_rad=qerr,
        joint_rate_rmse_rad_s=derr,
        axial_slip_m_s=float(np.abs(trace["slip"][used][contacts]).mean())
        if contacts.any()
        else None,
        joint_jitter_rad_s2=rms(np.diff(motion[:, :12], n=2, axis=0) / dt**2)
        if len(motion) >= 3
        else None,
    )
    if "action" in trace and len(motion) > 1:
        row["action_rate_rms"] = rms(np.diff(trace["action"][used], axis=0))
    count = round(0.5 / dt)
    if end >= stop + count and policy != "expert":
        stop_samples = trace["velocity"][max(stop, end - count) : end, :2]
        row["terminal_stop_speed_m_s"] = rms(np.linalg.norm(stop_samples, axis=-1))
    return row


@torch.no_grad()
def evaluate(args):
    ckpt = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if args.legacy_child:
        from go2w_supermimic.core.policy import StatefulActor

        policy = StatefulActor(ckpt, args.device)
    else:
        if ckpt["format"] != "go2w-native-shac":
            raise ValueError("Use --legacy-source to evaluate a V9 checkpoint")
        policy = Actor().to(args.device).eval()
        policy.load_state_dict(ckpt["actor"])
    speeds = torch.tensor(SPEEDS, device=args.device).repeat_interleave(args.repeats)
    env, bridge, control = make_mjlab(
        len(speeds), args.seed, args.device, args.seconds + args.stop + 5.0
    )
    try:
        control.value[:, 1] = speeds
        env.reset(seed=args.seed)
        decode = Go2WState(bridge)
        robot = bridge.robot.data
        joints = bridge.legs + bridge.wheels
        bias = robot.encoder_bias[:, bridge.legs]
        refs = ReferenceTracking(args.motion_bank, decode.default_q, env.step_dt, args.device)
        if not args.legacy_child and refs.manifest_sha256 != ckpt["motion_bank_sha256"]:
            raise ValueError("Evaluation motion bank differs from the training bank")
        dt = env.step_dt
        stop, steps = round(args.seconds / dt), round((args.seconds + args.stop) / dt)
        ends = torch.full((len(speeds),), steps, device=args.device, dtype=torch.long)
        failures = torch.zeros((len(speeds), 2), device=args.device, dtype=torch.bool)
        body_ids, _ = bridge.robot.find_bodies(WHEEL_BODIES, preserve_order=True)
        proprio = decode(env.sim.data.qpos, env.sim.data.qvel)[0]
        previous = torch.zeros(len(speeds), 16, device=args.device)
        history = actor_frame(proprio, previous, control.value, bias)[:, None].expand(
            -1, HISTORY, -1
        )
        traces = {}
        for step in range(steps):
            if step == stop:
                control.value.zero_()
                latest = actor_frame(proprio, previous, control.value, bias)
                history = torch.cat((history[:, :-1], latest[:, None]), dim=1)
            if args.legacy_child:
                order = torch.cat(
                    [term.flatten(1) for term in history.split(OBS_WIDTHS, dim=-1)], -1
                )
                action = policy(order)
            else:
                action = policy(history)
            _, _, failed, timeout, _ = env.step(bridge.env_action(action))
            pose = torch.cat(
                (
                    robot.root_link_pos_w - env.scene.env_origins,
                    robot.root_link_quat_w,
                    robot.joint_pos[:, joints],
                ),
                -1,
            )
            proprio = decode(env.sim.data.qpos, env.sim.data.qvel)[0]
            rotation = env.sim.data.geom_xmat[:, bridge.geoms].reshape(-1, 4, 3, 3)
            axle = rotation[..., 2]
            z = axle[..., 2]
            center = env.sim.data.geom_xpos[:, bridge.geoms]
            omega = robot.body_link_ang_vel_w[:, body_ids]
            v_center = robot.body_link_lin_vel_w[:, body_ids] + torch.linalg.cross(
                omega,
                center - robot.body_link_pos_w[:, body_ids],
            )
            lift = center[..., 2] - 0.026 * z.abs() - 0.086 * (1 - z.square()).clamp_min(0.0).sqrt()
            fields = dict(
                pose=pose,
                velocity=torch.cat((horizontal_velocity(proprio), proprio[:, 9:10]), -1),
                contact=bridge.contacts()[:, :4] > 0.5,
                motion=motion_features(proprio),
                action=action,
                lift=lift,
                slip=axial_at_support(axle, v_center, omega),
                command=control.value.clone(),
            )
            for key, value in fields.items():
                traces.setdefault(key, []).append(value)
            done = failed | timeout
            fresh = done & (ends == steps)
            ends[fresh] = step + 1
            failures[fresh, 0] = env.termination_manager.get_term("fell_over")[fresh]
            failures[fresh, 1] = env.termination_manager.get_term("illegal_nonwheel_contact")[fresh]
            if done.any():
                env.reset(env_ids=done.nonzero().flatten())
                if args.legacy_child:
                    policy.reset(done)
                proprio = decode(env.sim.data.qpos, env.sim.data.qvel)[0]
            previous = bridge.env_action(action) if args.legacy_child else action
            history = append(history, actor_frame(proprio, previous, control.value, bias))
        data = {key: torch.stack(value).cpu().numpy() for key, value in traces.items()}
        ends, failures = ends.cpu().numpy(), failures.cpu().numpy()
        if any(not np.isfinite(values).all() for values in data.values()):
            raise FloatingPointError("Non-finite stock MJLab trajectory")
        rows = []
        for i in range(len(speeds)):
            trace = {key: values[:, i] for key, values in data.items()}
            speed = SPEEDS[i // args.repeats]
            rows.append(
                measures(
                    trace,
                    refs,
                    speed,
                    round(args.warmup / dt),
                    stop,
                    ends[i],
                    failures[i],
                    i % args.repeats,
                    args.label,
                    "stock_MJLab",
                )
            )
        args.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.output / "telemetry.npz",
            **data,
            ends=ends,
            failures=failures,
            speeds=speeds.cpu().numpy(),
            dt=dt,
        )
        payload = dict(
            policy=args.label,
            checkpoint=str(args.checkpoint.resolve()),
            seed=args.seed,
            repeats=args.repeats,
            motion_bank_sha256=refs.manifest_sha256,
            default_q=decode.default_q.tolist(),
            metrics=rows,
            wall_seconds=ckpt.get("wall_seconds"),
            physical_steps=ckpt.get("physical_steps"),
            actor_updates=ckpt.get("actor_updates"),
            critic_updates=ckpt.get("critic_updates"),
        )
        (args.output / "results.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n"
        )
    finally:
        env.close()


def expert_rows(args, default_q):
    # Use the validated reference arrays and evaluate axial slip from the same
    # compiled wheel geometry via native MuJoCo object kinematics.
    env, bridge, _ = make_mjlab(1, 0, args.device, 15.0)
    try:
        model = env.sim.mj_model
        data = mujoco.MjData(model)
        bank = ReferenceTracking(args.motion_bank, torch.tensor(default_q), env.step_dt, "cpu")
        decode = Go2WState(bridge)
        joints = np.r_[
            decode.leg_q.cpu().numpy(),
            bridge.robot.indexing.joint_q_adr[bridge.wheels].cpu().numpy(),
        ]
        dofs = np.r_[decode.leg_v.cpu().numpy(), decode.wheel_v.cpu().numpy()]
        geoms = bridge.geoms.cpu().numpy()
        indices = decode.base_v.cpu().numpy()
        rows = []
        for speed in SPEEDS:
            entry, path = bank.entries[round(speed * 100)]
            with np.load(path, allow_pickle=False) as clip:
                steady = np.isclose(clip["command"][:, 1], speed)
                pos, quat, leg, wheel, leg_v, wheel_v, lin, ang, contact, points = [
                    clip[key][steady]
                    for key in (
                        "base_pos",
                        "base_quat",
                        "leg_q",
                        "wheel_q",
                        "leg_qd",
                        "wheel_qd",
                        "base_lin_vel",
                        "base_ang_vel",
                        "contact_mask",
                        "contact_point",
                    )
                ]
            rotation = Rotation.from_quat(quat, scalar_first=True)
            yaw = rotation.as_euler("xyz")[:, 2]
            c, s = np.cos(yaw), np.sin(yaw)
            body_ang = rotation.inv().apply(ang)
            velocity = np.stack(
                (c * lin[:, 0] + s * lin[:, 1], -s * lin[:, 0] + c * lin[:, 1], body_ang[:, 2]), -1
            )
            poses = np.concatenate((pos, quat, leg, wheel), -1)
            axis = np.empty((len(poses), 4, 3))
            twist = np.empty((len(poses), 4, 6))
            for j, pose in enumerate(poses):
                data.qpos[:7] = pose[:7]
                data.qpos[joints] = pose[7:]
                data.qvel[indices] = np.r_[lin[j], body_ang[j]]
                data.qvel[dofs] = np.r_[leg_v[j], wheel_v[j]]
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                mujoco.mj_comVel(model, data)
                for k, geom in enumerate(geoms):
                    axis[j, k] = data.geom_xmat[geom].reshape(3, 3)[:, 2]
                    mujoco.mj_objectVelocity(
                        model, data, mujoco.mjtObj.mjOBJ_GEOM, geom, twist[j, k], 0
                    )
            slip = axial_at_support(
                torch.from_numpy(axis),
                torch.from_numpy(twist[..., 3:]),
                torch.from_numpy(twist[..., :3]),
            ).numpy()
            trace = dict(
                pose=poses,
                velocity=velocity,
                contact=contact,
                lift=points[..., 2],
                motion=np.concatenate((leg - np.array(default_q), wheel_v), -1),
                slip=slip,
            )
            rows.append(
                measures(
                    trace,
                    bank,
                    speed,
                    0,
                    len(velocity),
                    len(velocity),
                    (False, False),
                    0,
                    "expert",
                    entry["source"]["type"],
                )
            )
        return rows
    finally:
        env.close()


def compare(args):
    reports = [json.loads((root / "results.json").read_text()) for root in args.evaluations]
    if len({(r["seed"], r["repeats"], r["motion_bank_sha256"]) for r in reports}) != 1:
        raise ValueError("Evaluation seeds, trial counts and reference banks must match")
    expert = expert_rows(args, reports[0]["default_q"])
    policies = {result["policy"]: result["metrics"] for result in reports}
    policies["expert"] = expert
    rows = []
    for label, trials in policies.items():
        groups = {speed: [row for row in trials if row["speed"] == speed] for speed in SPEEDS}
        for speed, group in groups.items():
            summary = dict(
                policy=label,
                speed=speed,
                trials=len(group),
                falls=sum(row["fall"] for row in group),
                collisions=sum(row["collision"] for row in group),
                early_stops=sum(row["early_stop"] for row in group),
            )
            for key in KEY_METRICS:
                valid = [row[key] for row in group if row[key] is not None]
                summary[key] = float(np.mean(valid)) if valid else None
            rows.append(summary)
    for row in rows:
        opposite = next(
            r for r in rows if r["policy"] == row["policy"] and r["speed"] == -row["speed"]
        )
        vy, paired = row["mean_vy_m_s"], opposite["mean_vy_m_s"]
        row["signed_symmetry_gap_m_s"] = (
            abs(vy + paired) if vy is not None and paired is not None else None
        )
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in (("summary", rows), ("trials", sum(policies.values(), []))):
        with (args.output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    (args.output / "summary.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    policy = modes.add_parser("policy")
    policy.add_argument("--checkpoint", type=Path, required=True)
    policy.add_argument("--label", required=True)
    policy.add_argument("--legacy-source", type=Path)
    policy.add_argument("--legacy-child", action="store_true", help=argparse.SUPPRESS)
    policy.add_argument("--seed", type=int, default=2026)
    policy.add_argument("--repeats", type=int, default=3)
    policy.add_argument("--seconds", type=float, default=10.0)
    policy.add_argument("--warmup", type=float, default=2.0)
    policy.add_argument("--stop", type=float, default=2.0)
    summary = modes.add_parser("compare")
    summary.add_argument("evaluations", nargs="+", type=Path)
    for child in (policy, summary):
        child.add_argument("--motion-bank", type=Path, required=True)
        child.add_argument("--output", type=Path, required=True)
        child.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.mode == "compare":
        compare(args)
    elif args.legacy_source:
        from tools.go2w_reference.reference_source import TOOL_DIR, aligned_source

        with aligned_source(
            args.legacy_source,
            accelerated=True,
            optimization_config=TOOL_DIR / "precision_post_training_config.json",
            motion_estimation_config=TOOL_DIR / "motion_estimation_config.json",
        ) as source:
            argv = [
                sys.executable,
                "-m",
                "tools.go2w_had.evaluate",
                "policy",
                "--legacy-child",
                "--checkpoint",
                str(args.checkpoint),
                "--label",
                args.label,
                "--seed",
                str(args.seed),
                "--repeats",
                str(args.repeats),
                "--seconds",
                str(args.seconds),
                "--warmup",
                str(args.warmup),
                "--stop",
                str(args.stop),
                "--device",
                args.device,
                "--motion-bank",
                str(args.motion_bank),
                "--output",
                str(args.output),
            ]
            subprocess.run(argv, env={**os.environ, "PYTHONPATH": str(source)}, check=True)
    else:
        if not 0 <= args.warmup < args.seconds or args.stop < 0 or args.repeats < 1:
            parser.error("Require 0 <= warmup < seconds, stop >= 0 and at least one repeat")
        evaluate(args)


if __name__ == "__main__":
    main()
