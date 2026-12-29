"""Evaluate new HAD or V9 actors with unmodified MJLab dynamics."""

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.nn.functional import normalize

from .env import make_mjlab
from .physics import Go2WState
from .policy import HISTORY, Actor, actor_frame, append
from .reference_tracking import (
    STAND,
    ReferenceTracking,
    admitted_entries,
    body_twist,
    category,
    command_key,
    motion_features,
)

SPEEDS = (-0.4, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.4)
WHEEL_BODIES = tuple(f"{leg}_wheel_link" for leg in ("FL", "FR", "RL", "RR"))
OBS_WIDTHS = (3, 3, 12, 12, 4, 16, 3)
KEY_METRICS = (
    "mean_vx_m_s",
    "mean_vy_m_s",
    "mean_wz_rad_s",
    "bias_vx_m_s",
    "bias_vy_m_s",
    "bias_wz_rad_s",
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
    "contact_agreement",
    "zero_speed_drift_m",
    "zero_speed_yaw_drift_rad",
    "settling_time_seconds",
    "stop_latency_seconds",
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


def phase_error(bank, key, motion, contacts):
    if not len(motion):
        return None, None, None
    idx = bank.id_from_tick[key]
    period = min(bank.periods[key], len(motion))
    windows = len(motion) // period
    features = bank.tensor(motion[: windows * period], dtype=torch.float32).view(
        windows, period, -1
    )
    history = torch.cat((features[:, :1].expand(-1, bank.history - period, -1), features), dim=1)
    ids = torch.full((windows,), idx, device=bank.device)
    count = torch.full_like(ids, period)
    phase = bank.search(history, ids, count)
    lag = bank.lag[-period:]
    target = bank.target_windows(ids, phase, lag)
    reference_contacts = bank.contacts[ids[:, None], bank.target_frames(ids, phase, lag)]
    observed = bank.tensor(contacts[: windows * period], dtype=torch.bool).reshape(
        windows, period, 4
    )
    error = features[..., :12] - target[..., :12]
    return (
        error.square().mean().sqrt().item(),
        error.diff(dim=1).square().mean().sqrt().item() / bank.dt if period > 1 else None,
        (observed == reference_contacts).float().mean().item(),
    )


def settling_time(velocity, command, dt):
    length = round(0.30 / dt)
    if len(velocity) < length:
        return None
    tolerance = np.where(
        command != 0, np.maximum(0.20 * np.abs(command), [0.003, 0.003, 0.008]), [0.02, 0.02, 0.05]
    )
    good = (np.abs(velocity - command) <= tolerance).all(-1)
    hits = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(good, length).all(-1))
    return float(hits[0] * dt) if len(hits) else None


def measures(
    trace,
    bank,
    key,
    onset,
    start,
    stop,
    end,
    failure,
    trial,
    policy,
    source,
    case,
    segment,
    after_move,
):
    dt = bank.dt
    used = slice(start, min(stop, end))
    command = np.asarray(key) / 100
    failure_in_segment = onset < end <= stop and any(failure)
    row = dict(
        policy=policy,
        source=source,
        case=case,
        segment=segment,
        category=category(key),
        vx_cmd=command[0],
        vy_cmd=command[1],
        wz_cmd=command[2],
        trial=trial,
        steady_seconds=max(0, min(stop, end) - start) * dt,
        fall=bool(failure_in_segment and failure[0]),
        collision=bool(failure_in_segment and failure[1]),
        early_stop=bool(end < stop and onset < end),
        failure_time_seconds=end * dt if failure_in_segment else None,
    )
    row.update(dict.fromkeys(KEY_METRICS))
    response = trace["velocity"][onset : min(stop, end)]
    if len(response):
        row["settling_time_seconds"] = settling_time(response, command, dt)
        if after_move and key == STAND:
            row["stop_latency_seconds"] = row["settling_time_seconds"]
            tail = response[-round(0.5 / dt) :]
            row["terminal_stop_speed_m_s"] = rms(np.linalg.norm(tail[:, :2], axis=-1))
        if key == STAND:
            pose = trace["pose"][onset : min(stop, end)]
            row["zero_speed_drift_m"] = float(
                np.linalg.norm(pose[:, :2] - pose[:1, :2], axis=-1).max()
            )
            yaw = Rotation.from_quat(pose[:, 3:7], scalar_first=True).as_euler("xyz")[:, 2]
            row["zero_speed_yaw_drift_rad"] = float(np.abs(np.unwrap(yaw) - yaw[0]).max())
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
    qerr, derr, contact_agreement = phase_error(bank, key, motion, contacts)
    for axis, name, units in zip(
        range(3), ("vx", "vy", "wz"), ("m_s", "m_s", "rad_s"), strict=True
    ):
        mean = float(velocity[:, axis].mean())
        row.update(
            {
                f"mean_{name}_{units}": mean,
                f"bias_{name}_{units}": float(mean - command[axis]),
                f"rmse_{name}_{units}": rms(velocity[:, axis] - command[axis]),
            }
        )
    row.update(
        roll_rms_rad=rms(rotations[:, 0]),
        pitch_rms_rad=rms(rotations[:, 1]),
        peak_lift_mm=float(lift.max() * 1000),
        mean_lift_mm=float(lift.max(-1).mean() * 1000),
        alternations_hz=alternations / (len(code) * dt),
        diagonal_fraction=float(np.isin(code, (6, 9)).mean()),
        diagonal_mean_ms=float(np.mean([length for _, length in stable]) * dt * 1000)
        if stable
        else 0.0,
        diagonal_max_ms=max((length for _, length in stable), default=0.0) * dt * 1000,
        contact_agreement=contact_agreement,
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
    return row


def fixed_name(key):
    if key == STAND:
        return "stand"
    return "_".join(
        f"{axis}{tick:+d}" for axis, tick in zip(("vx", "vy", "wz"), key, strict=True) if tick
    )


def evaluation_cases(entries, dt, args):
    lateral = [(0, round(speed * 100), 0) for speed in SPEEDS]
    fixed = lateral
    switches = {}
    if args.suite == "omni":
        forward = [(tick, 0, 0) for tick in (-50, -20, -5, 5, 20, 50, 100)]
        yaw = [(0, 0, tick) for tick in (-80, -40, -5, -1, 1, 5, 40, 80)]
        composite = [key for key in entries if category(key) == "composite"]
        select = np.linspace(0, max(len(composite) - 1, 0), min(len(composite), 4), dtype=int)
        fixed = forward + lateral + yaw + [STAND] + [composite[i] for i in select]
        switches = {
            "start_change_direction": (STAND, (0, 10, 0), (0, -10, 0)),
            "speed_changes": ((5, 0, 0), (40, 0, 0), (5, 0, 0)),
            "change_motion_type": ((0, -15, 0), (0, 0, 25), (-20, 0, 0)),
        }
    if args.commands:
        fixed = list(dict.fromkeys(command_key(command) for command in args.commands))
    fixed_steps = round(args.seconds / dt)
    switch_steps = round(args.segment / dt)
    rest = round(args.stop / dt)
    cases = {fixed_name(key): [(key, fixed_steps)] for key in fixed}
    cases.update(
        {
            name: [(key, switch_steps) for key in keys]
            for name, keys in switches.items()
            if not args.fixed_only
        }
    )
    for segments in cases.values():
        if rest and segments[-1][0] != STAND:
            segments.append((STAND, rest))
        for key, length in segments:
            if key not in entries:
                raise KeyError(f"No admitted evaluation reference for {key}")
            if length < 1:
                raise ValueError("An evaluation segment is shorter than one control step")
    return cases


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
    manifest = json.loads((args.motion_bank / "manifest.json").read_text())
    cases = evaluation_cases(dict(admitted_entries(manifest)), manifest["dt"], args)
    env, bridge, control = make_mjlab(
        len(cases) * args.repeats,
        args.seed,
        args.device,
        max(args.seconds, 3 * args.segment) + args.stop + 5.0,
    )
    try:
        decode = Go2WState(bridge)
        robot = bridge.robot.data
        joints = bridge.legs + bridge.wheels
        bias = robot.encoder_bias[:, bridge.legs]
        refs = ReferenceTracking(args.motion_bank, decode.default_q, env.step_dt, args.device)
        if not args.legacy_child and refs.manifest_sha256 != ckpt["motion_bank_sha256"]:
            raise ValueError("Evaluation motion bank differs from the training bank")
        dt = env.step_dt
        lengths = [sum(length for _, length in segments) for segments in cases.values()]
        steps = max(lengths)
        scheduled = torch.zeros(steps, env.num_envs, 3, device=args.device)
        expected_ends = torch.full((env.num_envs,), steps, dtype=torch.long, device=args.device)
        for i, (segments, length) in enumerate(zip(cases.values(), lengths, strict=True)):
            lanes = slice(i * args.repeats, (i + 1) * args.repeats)
            expected_ends[lanes] = length
            onset = 0
            for key, span in segments:
                scheduled[onset : onset + span, lanes] = refs.commands[refs.id_from_tick[key]]
                onset += span
        control.value.copy_(scheduled[0])
        env.reset(seed=args.seed)
        ends = expected_ends.clone()
        failures = torch.zeros((env.num_envs, 2), device=args.device, dtype=torch.bool)
        body_ids, _ = bridge.robot.find_bodies(WHEEL_BODIES, preserve_order=True)
        proprio = decode(env.sim.data.qpos, env.sim.data.qvel)[0]
        previous = torch.zeros(env.num_envs, 16, device=args.device)
        history = actor_frame(proprio, previous, control.value, bias)[:, None].expand(
            -1, HISTORY, -1
        )
        traces = {}
        for step in range(steps):
            if step:
                control.value.copy_(scheduled[step])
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
                velocity=body_twist(proprio),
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
            fresh = done & (ends == expected_ends) & (step < expected_ends)
            ends[fresh] = step + 1
            failures[fresh, 0] = env.termination_manager.get_term("fell_over")[fresh]
            failures[fresh, 1] = env.termination_manager.get_term("illegal_nonwheel_contact")[fresh]
            if done.any():
                env.reset(env_ids=done.nonzero().flatten())
                if args.legacy_child:
                    policy.reset(done)
                proprio = decode(env.sim.data.qpos, env.sim.data.qvel)[0]
            previous = bridge.env_action(action) if args.legacy_child else action
            previous = torch.where(done[:, None], 0.0, previous)
            latest = actor_frame(proprio, previous, control.value, bias)
            history = append(history, latest)
            history = torch.where(done[:, None, None], latest[:, None], history)
        count = len(cases) * args.repeats
        data = {key: torch.stack(value)[:, :count].cpu().numpy() for key, value in traces.items()}
        ends, failures = ends[:count].cpu().numpy(), failures[:count].cpu().numpy()
        if any(not np.isfinite(values).all() for values in data.values()):
            raise FloatingPointError("Non-finite stock MJLab trajectory")
        rows = []
        for i, (name, segments) in enumerate(cases.items()):
            switched = name != fixed_name(segments[0][0])
            for trial in range(args.repeats):
                lane = i * args.repeats + trial
                trace = {key: values[:, lane] for key, values in data.items()}
                onset = 0
                for segment, (key, span) in enumerate(segments):
                    warmup = (
                        min(round(args.warmup / dt), span // 2)
                        if switched or segment
                        else round(args.warmup / dt)
                    )
                    rows.append(
                        measures(
                            trace,
                            refs,
                            key,
                            onset,
                            onset + warmup,
                            onset + span,
                            ends[lane],
                            failures[lane],
                            trial,
                            args.label,
                            "stock_MJLab",
                            name,
                            segment,
                            segment > 0 and segments[segment - 1][0] != STAND,
                        )
                    )
                    onset += span
        args.output.mkdir(parents=True, exist_ok=True)
        labels = np.repeat(list(cases), args.repeats)
        np.savez_compressed(
            args.output / "telemetry.npz",
            **data,
            ends=ends,
            failures=failures,
            case_names=labels,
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
            cases=cases,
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


def expert_rows(args, default_q, keys):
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
        for key in sorted(keys):
            entry, path = bank.entries[key]
            with np.load(path, allow_pickle=False) as clip:
                steady = np.isclose(
                    clip["command"], np.asarray(key) / 100, atol=1e-6, rtol=0.0
                ).all(-1)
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
                    key,
                    0,
                    0,
                    len(velocity),
                    len(velocity),
                    (False, False),
                    0,
                    "expert",
                    entry["source"]["type"],
                    fixed_name(key),
                    0,
                    False,
                )
            )
        return rows
    finally:
        env.close()


def compare(args):
    reports = [json.loads((root / "results.json").read_text()) for root in args.evaluations]
    if len({(r["seed"], r["repeats"], r["motion_bank_sha256"]) for r in reports}) != 1:
        raise ValueError("Evaluation seeds, trial counts and reference banks must match")
    cases = reports[0]["cases"]
    if any(record["cases"] != cases for record in reports):
        raise ValueError("Evaluation schedules differ")
    keys = {tuple(key) for segments in cases.values() for key, _ in segments}
    expert = expert_rows(args, reports[0]["default_q"], keys)
    policies = {result["policy"]: result["metrics"] for result in reports}
    policies["expert"] = expert
    rows = []
    command_columns = ("vx_cmd", "vy_cmd", "wz_cmd")
    for label, trials in policies.items():
        groups = defaultdict(list)
        for row in trials:
            groups[(row["case"], row["segment"])].append(row)
        for (case, segment), group in groups.items():
            summary = dict(
                policy=label,
                case=case,
                segment=segment,
                category=group[0]["category"],
                **{key: group[0][key] for key in command_columns},
                trials=len(group),
                falls=sum(row["fall"] for row in group),
                collisions=sum(row["collision"] for row in group),
                early_stops=sum(row["early_stop"] for row in group),
            )
            for key in KEY_METRICS:
                valid = [row[key] for row in group if row[key] is not None]
                summary[key] = float(np.mean(valid)) if valid else None
            summary["settled_trials"] = sum(
                row["settling_time_seconds"] is not None for row in group
            )
            rows.append(summary)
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
    policy.add_argument("--segment", type=float, default=4.0)
    policy.add_argument("--suite", choices=("omni", "lateral"), default="omni")
    policy.add_argument("--command", dest="commands", type=float, nargs=3, action="append")
    policy.add_argument("--fixed-only", action="store_true")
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
            argv += ["--suite", args.suite, "--segment", str(args.segment)]
            if args.fixed_only:
                argv.append("--fixed-only")
            for command in args.commands or []:
                argv += ["--command", *map(str, command)]
            subprocess.run(argv, env={**os.environ, "PYTHONPATH": str(source)}, check=True)
    else:
        if (
            not 0 <= args.warmup < args.seconds
            or args.stop < 0
            or args.segment <= 0
            or args.repeats < 1
        ):
            parser.error("Require 0 <= warmup < seconds, stop >= 0 and at least one repeat")
        evaluate(args)


if __name__ == "__main__":
    main()
