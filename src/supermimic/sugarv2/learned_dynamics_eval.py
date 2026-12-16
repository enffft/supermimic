"""Paired MuJoCo replay with an explicit, isolated feedforward source."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from supermimic.kinematics.rotations import heading_yaw, wrap_to_pi
from supermimic.sugarv2.ball_teacher import TCP, Q
from supermimic.sugarv2.dynamic_control import root_pose_errors
from supermimic.sugarv2.dynamic_execution import TORQUE_INDICES
from supermimic.sugarv2.dynamic_reference import DT, JOINTS, REF_TCP
from supermimic.sugarv2.dynamic_wheels import wheel_position_fk
from supermimic.sugarv2.learned_dynamics import (
    ARMS,
    LEGS,
    DynamicsNetwork,
    DynamicsRuntime,
    physical_proprioception,
)
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.learned_dynamics_fit import error_metrics
from supermimic.sugarv2.student_disturbance import STRENGTHS, PhysicalDisturbance
from supermimic.sugarv2.student_evaluate import cases, physical_metrics, rms
from supermimic.sugarv2.student_rollout import Demonstrations, rollout, summarize

MODES = ("table_b", "learned", "none")
TRACKING_NAMES = (
    "base_xy_m",
    "base_yaw_rad",
    "base_height_m",
    "base_tilt_rad",
    "leg_rad",
    "arm_rad",
    "tcp_m",
    "wheel_center_body_m",
)


class PairedDisturbance(PhysicalDisturbance):
    def __call__(self, step, phase, motor):
        # Always use the longer interval after 3 s. Timing and random draws
        # now depend only on layout, seed and physical control-step number.
        return super().__call__(step, torch.full_like(phase, 2), motor)


def tracking(state, ref):
    _, _, tilt_squared, _ = root_pose_errors(state[:, :13], ref[:, :13])
    tilt = 2 * (tilt_squared.sqrt() / 2).clamp_max(1).asin()
    joints = state[:, Q] - ref[:, JOINTS]
    wheels = wheel_position_fk(state[:, Q][:, list(LEGS)])
    wheel_ref = wheel_position_fk(ref[:, JOINTS][:, list(LEGS)])
    return torch.stack(
        (
            (state[:, :2] - ref[:, :2]).norm(dim=-1),
            wrap_to_pi(heading_yaw(state[:, 3:7]) - heading_yaw(ref[:, 3:7])).abs(),
            (state[:, 2] - ref[:, 2]).abs(),
            tilt.abs(),
            joints[:, list(LEGS)].square().mean(-1).sqrt(),
            joints[:, list(ARMS)].square().mean(-1).sqrt(),
            (state[:, TCP] - ref[:, REF_TCP.start : REF_TCP.start + 3]).norm(dim=-1),
            (wheels - wheel_ref).square().sum(-1).mean(-1).sqrt(),
        ),
        dim=-1,
    )


def recovery_metrics(episode):
    active = episode["perturbation_active"].astype(bool)
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    stops = np.flatnonzero(active & ~np.r_[active[1:], False]) + 1
    # A return within 1.5 times each pre-burst error or the indicated floor
    # must last five samples and occur before the next injected burst.
    components = [0, 1, 4, 6]
    floors = np.array([0.05, 0.08, 0.035, 0.05])
    errors = episode["reference_errors"][:, components]
    durations = []
    for i, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        limit = starts[i + 1] if i + 1 < len(starts) else len(errors)
        threshold = np.maximum(floors, 1.5 * errors[max(0, start - 5) : start].mean(0))
        good = (errors[stop:limit] <= threshold).all(1)
        windows = (
            np.flatnonzero(np.convolve(good, np.ones(5), mode="valid") == 5)
            if len(good) >= 5
            else []
        )
        durations.append(float((windows[0] + 5) * DT) if len(windows) else None)
    return durations


def episode_metrics(episode, bank):
    spec = bank.execution_spec
    result = summarize(episode) | physical_metrics(episode, spec, bank.basket.numpy())
    stable = episode["event"][:, 2].astype(bool)
    dt = DT
    longest = max(
        (
            len(run)
            for run in np.split(
                np.flatnonzero(stable), np.flatnonzero(np.diff(np.flatnonzero(stable)) != 1) + 1
            )
        ),
        default=0,
    )
    if "executed_motor23" in episode:
        result.update(
            {
                "executed_" + key: value
                for key, value in physical_metrics(
                    episode | {"motor23": episode["executed_motor23"]}, spec, bank.basket.numpy()
                ).items()
                if "rate" in key or "acceleration" in key
            }
        )
    result.update(
        {
            "stable_hold_s": float(stable.sum() * dt),
            "longest_stable_hold_s": float(longest * dt),
            "balls_held_2s": sum(
                int(
                    np.convolve(stable[episode["task"] == task], np.ones(100), mode="valid").max()
                    == 100
                )
                for task in np.unique(episode["task"])
                if (episode["task"] == task).sum() >= 100
            ),
            "legal_assisted_releases": int(episode["assist"][:, 2].sum()),
            "assist_seconds": float(episode["assist"][:, 1].sum() * dt),
            "tracking": {
                name: rms(episode["reference_errors"][:, i])
                for i, name in enumerate(TRACKING_NAMES)
            },
            "actuator_projection_rate": float(episode["projected"].mean()),
            "recovery_s": recovery_metrics(episode) if "perturbation_active" in episode else [],
        }
    )
    if "feedforward" in episode:
        torque_delta = np.diff(episode["feedforward"], axis=0)
        result.update(
            output_clip_rate=float(episode["limited"].mean()),
            torque_rate_rms_nm_s=rms(torque_delta / dt),
            torque_jump_over_20mrad=float((np.abs(torque_delta) / spec.kp.numpy() > 0.02)
                                          .any(-1).mean()) if len(stable) > 1 else None,
        )
    return result


@torch.inference_mode()
def replay(controller, lane, args, selected):
    bank = lane.bank
    spec = bank.execution_spec
    runtime = None
    if args.mode == "learned":
        model, metadata = DynamicsNetwork.load(args.weights, args.device, kp=spec.kp)
        if metadata["data"]["control"] != bank.prior_identity["control"]:
            raise ValueError("Dynamics checkpoint was fitted under a different control contract")
        runtime = DynamicsRuntime(model)

    records = []
    disturbance = None
    if args.disturbance:
        disturbance = PairedDisturbance(
            lane, [row["layout"] for row in selected], args.seed, STRENGTHS[args.disturbance]
        )

    def command(lane, state, _):
        condition = bank.actor_condition(state, lane.last, lane.reference, lane.frame, lane.gate)
        logits = controller.actor(*(x.to(controller.device) for x in condition)).cpu()
        override, limited = None, torch.zeros((lane.count, len(TORQUE_INDICES)), dtype=torch.bool)
        if runtime is not None:
            prediction, clipped = runtime.predict(physical_proprioception(state))
            override, limited = prediction.cpu(), clipped.cpu()
            if not torch.isfinite(override).all():
                raise FloatingPointError("Non-finite Dynamics Network compensation")
        elif args.mode == "none":
            override = state.new_zeros(limited.shape)
        diagnostics = []
        motor, execution = bank.execute(
            logits,
            lane.reference,
            lane.frame,
            gate=lane.gate,
            state=state,
            return_exec=True,
            feedforward=override,
            motor_diagnostics=diagnostics,
        )
        details = diagnostics[0]
        table, valid = bank.fixed_feedforward(lane.reference, details["command_frame"])
        ref = bank.at(lane.reference, lane.frame)
        record = {
            "feedforward": details["torque_pre"],
            "table": torch.where(valid[:, None], table, 0.0),
            "limited": limited,
            "projected": details["projected"],
            "reference_errors": tracking(state, ref),
            "reference_root": ref[:, :7],
            "reference_tcp": ref[:, REF_TCP.start : REF_TCP.start + 3],
            "control_frame": details["control_frame"],
            "command_frame": details["command_frame"],
        }
        if args.video:
            p, _ = lane.reference_state(lane.rows, lane.reference, lane.frame)
            p[:, lane.ball_q] = lane.qpos[:, lane.ball_q]
            record.update({"qpos": lane.qpos.clone(), "reference_qpos": p})
        records.append({key: value.numpy() for key, value in record.items()})
        return motor, execution

    started = perf_counter()
    trace, reconstruction = rollout(lane, command, args.steps, disturbance=disturbance)
    elapsed = perf_counter() - started
    data = {key: np.stack([row[key] for row in records]) for key in records[0]}
    result, errors = [], []
    for i, row in enumerate(selected):
        episode = trace.episode(i)
        n = len(episode["state"])
        episode.update({key: values[:n, i] for key, values in data.items()})
        if "teacher_motor23" in episode:
            episode["motor23"] = episode["teacher_motor23"]
            episode["exec41"] = episode["teacher_exec41"]
        errors.append(episode["feedforward"] - episode["table"])
        result.append({**row, **episode_metrics(episode, bank)})
        if disturbance is not None:
            result[-1].update(disturbance.birth[i])
        if args.save_traces or args.video:
            np.savez(args.output / f"{row['episode_id']:04d}.npz", **episode)
    timing = {
        "batch_steps": len(records),
        "physical_steps": sum(trace.length).item(),
        "seconds": elapsed,
        "max_exec_reconstruction": reconstruction,
    }
    return result, errors, timing


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(1)
    if (args.mode == "learned") != bool(args.weights):
        raise ValueError("Provide --weights only for learned feedforward")
    args.demo_test = None
    selected = cases(args)
    if args.per_count:
        rng = np.random.default_rng(args.seed)
        counts = np.asarray(
            [
                len(json.loads((Path(row["path"]) / "record.json").read_text())["scene"]["balls"])
                for row in selected
            ]
        )
        selected = [
            selected[i]
            for count in range(1, 5)
            for i in rng.permutation(np.flatnonzero(counts == count))[: args.per_count]
        ]
    if not selected or (args.video and len(selected) != 1):
        raise ValueError("Select a nonempty bank, or exactly one reference for video")
    args.output.mkdir(parents=True, exist_ok=False)
    controller = Demonstrations(args.controller, args.device)
    rows, errors, timing = [], [], []
    for start in range(0, len(selected), args.batch):
        items = selected[start : start + args.batch]
        lane = controller.open(
            [Path(row["path"]) for row in items], args.output / "scene.xml", args.cpus
        )
        try:
            result, batch_errors, elapsed = replay(controller, lane, args, items)
            kp = lane.bank.execution_spec.kp.numpy()
            rows.extend(result)
            errors.extend(batch_errors)
            timing.append(elapsed)
        finally:
            lane.close()
        print(
            json.dumps(
                {
                    "scenes": len(rows),
                    "success": sum(row["success"] for row in rows),
                    "first_lift": sum(row["first_lift"] for row in rows),
                    "falls": sum(row["falls"] for row in rows),
                    **elapsed,
                }
            ),
            flush=True,
        )
    write_json(
        args.output / "results.json",
        {
            "mode": args.mode,
            "weights": str(args.weights) if args.weights else None,
            "disturbance": args.disturbance,
            "seed": args.seed,
            "assist_hold": True,
            "scenes": rows,
            "timing": timing,
            "table_error": error_metrics(np.concatenate(errors), kp),
        },
    )
    if args.video:
        from supermimic.sugarv2.learned_dynamics_view import visualize

        visualize(args.output, selected[0]["episode_id"])
