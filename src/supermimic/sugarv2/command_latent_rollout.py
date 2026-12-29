"""Physical evaluation and bounded corrective demonstrations."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from supermimic.sugarv2.ball_teacher import BALL, CONTACT, TCP, Q
from supermimic.sugarv2.command_latent import (
    ACTION_GROUPS,
    INPUT_CLIP,
    INPUT_CONTRACT,
    ObservationHistory,
    TeacherControl,
    explicit_command,
    future_reference,
    physical_observation,
    unified_task,
)
from supermimic.sugarv2.command_latent_data import (
    DATA_FIELDS,
    assets,
    identity_for,
    load_actor,
    load_dynamics,
    supervision,
    write_shard,
)
from supermimic.sugarv2.dynamic_control import heading_velocity
from supermimic.sugarv2.dynamic_execution import compose_motion, motion_to_motor23
from supermimic.sugarv2.dynamic_ppo_reward import PhysicalTeacherReward
from supermimic.sugarv2.dynamic_priors import OFFSET_LIMIT_RAD
from supermimic.sugarv2.dynamic_reference import COMMAND, DT, JOINTS, REF_TCP
from supermimic.sugarv2.interaction_train import save_checkpoint
from supermimic.sugarv2.learned_dynamics_data import episodes, write_json
from supermimic.sugarv2.learned_dynamics_eval import episode_metrics, tracking
from supermimic.sugarv2.student_evaluate import cases, view_rollout
from supermimic.sugarv2.student_rollout import Demonstrations, rollout
from supermimic.sugarv2.tracking_control import GRIPPER_CONTROL, reference_gripper_motion
from supermimic.sugarv2.tracking_reward import rotation_error_squared

SNAPSHOT_FIELDS = (
    "full_start",
    "reference",
    "frame",
    "gate",
    "elapsed",
    "last",
    "tool_velocity",
    "completed_balls",
    "stable_frames",
    "held_2s",
    "wait_released",
    "seen_finger_contact",
    "episode_assisted",
    "episode_grasps",
    "assist_step",
    "eq_active",
    "eq_data",
)


def capture(lane, rows, *, history=None):
    state = {name: getattr(lane, name)[rows].clone() for name in (*SNAPSHOT_FIELDS, "qpos", "qvel")}
    return state if history is None else state | history.capture(rows)


def restore(lane, rows, snapshot, *, restart=False, history=None):
    lane.backend.set_state_tensor(rows, snapshot["qpos"], snapshot["qvel"])
    for name in SNAPSHOT_FIELDS:
        getattr(lane, name)[rows] = snapshot[name]
    if "end_reason" in snapshot:
        lane.end_reason[rows] = snapshot["end_reason"]
    if restart:
        lane.elapsed[rows] = 0
        lane.full_start[rows] = False
    lane.refresh()
    if history is not None:
        history.restore(rows, snapshot)


def balanced_layouts(clean, split, per_count, seed, *, smoke=False):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for row in episodes(clean):
        if row["split"] == split:
            groups[row["ball_count"]].append(row)
    return [
        row
        for count in range(1, 5)
        for row in (
            groups[count][:1]
            if smoke
            else [groups[count][i] for i in rng.permutation(len(groups[count]))[:per_count]]
        )
    ]


def score(rows):
    return tuple(
        sum(int(row[key]) for row in rows)
        for key in ("success", "placements", "first_lift", "first_contact")
    ) + (
        -sum(row["falls"] for row in rows),
        -float(np.mean([row["tracking"]["tcp_m"] for row in rows])),
    )


def reference_coverage_metrics(ep, row):
    """Coverage-weighted tracking quality, retaining all stalled/terminated prefixes."""
    with np.load(Path(row["path"]) / "episode.npz") as source:
        reference_contacts = source["contact_mask"]
    frames = ep["control_frame"].astype(np.int64)
    length = len(reference_contacts)
    counts = np.bincount(frames, minlength=length)
    visited = counts > 0
    errors = ep["reference_errors"]
    orientation = ep["orientation_error_rad"]
    core = np.column_stack((errors[:, 0], errors[:, 2], orientation, errors[:, 4], errors[:, 5], errors[:, 6]))
    scales = np.array([.20, .05, .20, .25, .25, .30])
    quality = (1 / (1 + (core / scales)**2)).mean(1)
    frame_quality = np.bincount(frames, weights=quality, minlength=length) / np.maximum(counts, 1)
    saturation = ep["action_near_bound"].mean(0)
    slopes = 1 - np.tanh(ep["raw_logits"][:, :-1].astype(np.float64))**2
    waiting = np.r_[False, np.diff(frames) == 0]
    return {
        "reference_progress": float((frames.max() + 1) / length),
        "reference_coverage": float(visited.mean()),
        "reference_length": length,
        "coverage_tracking_score": float(frame_quality.mean()),
        "wait_seconds": float(waiting.sum() * DT),
        "waiting_by_phase_s": {str(i): float((waiting & (ep["phase"] == i)).sum() * DT) for i in range(7)},
        "phase_tracking_rmse": {str(i): np.sqrt((core[ep["phase"] == i]**2).mean(0)).tolist()
                                for i in range(7) if (ep["phase"] == i).any()},
        "orientation_rmse_rad": float(np.sqrt((orientation**2).mean())),
        "action_saturation_fraction": saturation.tolist(),
        "raw_abs_p50_p95_max": np.quantile(abs(ep["raw_logits"]), [.5, .95, 1], axis=0).tolist(),
        "tanh_derivative_p01_p50_p99": np.quantile(slopes, [.01, .5, .99], axis=0).tolist(),
        "observation_clip_threshold": INPUT_CLIP,
        "observation_clip_fraction": ep["actual_obs_clip"].mean(0).tolist(),
        "wheel_contact_agreement": float((ep["pre_wheel_contact"].astype(bool) == reference_contacts[frames].astype(bool)).mean()),
    }



@torch.inference_mode()
def physical_evaluate(
    scenes, actor, dynamics, rows, cpus, output, steps, *, video=False, traces=False, viewer=False,
    reference_gripper=False, student_policy=False, oracle_gripper=False,
    initial_snapshot=None, student_recovery=None, prior_policy=False, cvae_diagnostics=False,
    disturbance_factory=None,
):
    if (prior_policy or cvae_diagnostics) and (student_policy or not hasattr(actor, "encode_prior")):
        raise ValueError("CVAE evaluation requires a CVAE Teacher and the Teacher control protocol")
    path = output / "scene.xml"
    lane = scenes.open([Path(row["path"]) for row in rows], path, cpus, with_tables=False)
    bank = lane.bank
    bank.reference_gripper = reference_gripper
    device = next(actor.parameters()).device
    control = TeacherControl(actor, dynamics, bank.execution_spec, lane.count)
    records = []
    if initial_snapshot is not None:
        restore(lane, lane.rows, initial_snapshot, restart=True, history=control.history)
        if "controls" in initial_snapshot:
            lane.controls.copy_(initial_snapshot["controls"])
            lane.io.write_control(lane.controls)
    if student_policy:
        from supermimic.sugarv2.student_dagger_train import SevereTracking
        from supermimic.sugarv2.tracking_validity import PhysicsMonitor, valid_state
        termination = SevereTracking(lane, **(student_recovery or {}))
        monitor = PhysicsMonitor(lane)
        previous = {}

        def post_step(state, following, done, switch, events):
            warning, reset = monitor.after(previous["native"])
            valid = valid_state(following, lane.qpos, lane.qvel) & ~warning & ~reset
            severe = termination.observe(lane, state, following, previous["clip"], lane.frame,
                                         previous["gate"], done, switch, valid)
            lane.end_reason[severe] = 10
            lane.end_reason[~valid] = 11
            return done | severe | ~valid
    else:
        post_step = None
    disturbance = disturbance_factory(lane, rows) if disturbance_factory is not None else None

    def command(lane, state, _):
        if student_policy:
            history = control.history.push(physical_observation(state, lane.last, bank.signature[1]))
            task = unified_task(bank, state, lane.reference, lane.gate)
            command_si = explicit_command(future_reference(bank, state, lane.reference, lane.frame, lane.gate)[:, 0])
            latent, motion, raw = actor(history.to(device), task.to(device), command_si.to(device))
            motion = motion.cpu()
            previous.update(native=monitor.before(), clip=lane.reference.clone(), gate=lane.gate.clone())
        else:
            history, task, command_si, ref = control.condition(
                bank, state, lane.last, lane.reference, lane.frame, lane.gate
            )
            history_device, task_device, command_device, ref = (
                value.to(device) for value in (history, task, command_si, ref)
            )
            if prior_policy:
                latent = actor.encode_prior(history_device, task_device, command_device)[0].tanh()
            elif hasattr(actor, "encode_posterior"):
                _, _, latent = actor.encode_posterior(
                    history_device, task_device, command_device, ref, sample=False
                )
            else:
                _, latent = actor.encode(command_device, ref)
            raw = actor.decoder.logits(history_device, task_device, command_device, latent)
            motion = actor.decoder.motion(raw).cpu()
        if dynamics is None:
            if reference_gripper and (not student_policy or oracle_gripper):
                motion = reference_gripper_motion(motion, bank, lane.reference, lane.frame, lane.gate)
            motor, execution = motion_to_motor23(motion, control.spec), motion
            servo = {"projected": (motion < actor.decoder.action_lower.cpu()) |
                                   (motion > actor.decoder.action_upper.cpu())}
        else:
            torque = control.feedforward(state)
            motor, execution = compose_motion(motion, torque, control.spec)
            servo = {
                "feedforward": torque,
                "limited": torque.abs() >= control.spec.kp * OFFSET_LIMIT_RAD,
                "projected": torch.cat((execution[:, :23] != motion, execution[:, 23:] != torque), -1),
            }
        target = bank.at(lane.reference, lane.frame)
        diagnostics = {
            **servo,
            "reference_errors": tracking(state, target),
            "reference_velocity_error": heading_velocity(state) - target[:, COMMAND],
            "reference_root": target[:, :7],
            "reference_tcp": target[:, REF_TCP.start : REF_TCP.start + 3],
            "control_frame": lane.frame,
            "command_frame": bank.command_frame(lane.reference, lane.frame, lane.gate),
            "decoder_observation": history[:, -1].clone(),
            "decoder_task": task,
            "command": command_si,
            "latent": latent.cpu(),
            "motion": motion,
            "last_motor": lane.last.clone(),
        }
        if cvae_diagnostics:
            posterior, prior = actor.distributions(history_device, task_device, command_device, ref)
            zp, zq = prior[0].tanh(), posterior[2]
            current = history_device, task_device, command_device
            ap = actor.decoder.motion(actor.decoder.logits(*current, zp))
            aq = actor.decoder.motion(actor.decoder.logits(*current, zq))
            _, clearance, lateral = bank.wheel_contact(state)
            diagnostics.update(cvae_latent_mse=(zp - zq).square().mean(-1).cpu(),
                               cvae_motion_error=(ap - aq).cpu(), cvae_turn=target[:, 12].abs() >= .20,
                               cvae_clearance=clearance, cvae_lateral_slip=lateral)
        if reference_gripper:
            knee = bank.legs[2::3]
            diagnostics["knee_error"] = (state[:, Q] - target[:, JOINTS])[:, knee]
            diagnostics["knee_reference"] = target[:, JOINTS][:, knee]
            diagnostics["knee_target"] = motion[:, knee]
            lo, hi = actor.decoder.action_lower.cpu(), actor.decoder.action_upper.cpu()
            diagnostics.update({
                "raw_logits": raw.cpu(),
                "action_near_bound": (torch.minimum(motion - lo, hi - motion) <= .01 * (hi - lo))[:, :-1],
                "actual_obs_clip": ((history[:, -1] - actor.decoder.obs_center.cpu()).abs() /
                                    actor.decoder.obs_scale.cpu()) > INPUT_CLIP,
                "pre_wheel_contact": lane.wheel_ground_contacts.clone(),
                "orientation_error_rad": rotation_error_squared(state[:, 3:7], target[:, 3:7]).sqrt(),
                "control_frame": lane.frame.clone(),
            })
        if video:
            pose, _ = lane.reference_state(lane.rows, lane.reference, lane.frame)
            pose[:, lane.ball_q] = lane.qpos[:, lane.ball_q]
            diagnostics.update({"qpos": lane.qpos.clone(), "reference_qpos": pose})
        if traces and reference_gripper:
            _, clearance, _ = bank.wheel_contact(state)
            diagnostics["wheel_clearance"] = clearance
        if not (video or traces or cvae_diagnostics):
            diagnostics = {
                k: diagnostics[k]
                for k in (
                    "feedforward",
                    "limited",
                    "projected",
                    "reference_errors",
                    "reference_velocity_error",
                    "knee_error",
                    "knee_reference",
                    "knee_target",
                    "raw_logits", "action_near_bound", "actual_obs_clip",
                    "orientation_error_rad", "control_frame", "pre_wheel_contact",
                ) if k in diagnostics
            }
        records.append({key: item.numpy() for key, item in diagnostics.items()})
        return motor, execution

    try:
        if viewer:
            trace, reconstruction = view_rollout(
                lane, command, steps, title="M1 SuperMimic Pure PD", pd=dynamics is None, post_step=post_step
            )
        else:
            trace, reconstruction = rollout(lane, command, steps, disturbance=disturbance,
                                             pd=dynamics is None, post_step=post_step,
                                             pre_step=getattr(disturbance, "before", None))
        values = {k: np.stack([record[k] for record in records]) for k in records[0]}
        results = []
        for i, row in enumerate(rows):
            ep = trace.episode(i)
            n = len(ep["event"])
            ep.update({key: data[:n, i] for key, data in values.items()})
            if student_policy and ep["reason"][-1] == 11:
                # Preserve the original trace for fault investigation. Metrics
                # from an invalid transition cannot be credited as success.
                np.savez(output / f"{row['episode_id']:04d}_invalid.npz", **ep)
                if n == 1:
                    raise RuntimeError(f"Invalid physics on first Student control step: {row['episode_id']}")
                ep = {key: value[:-1] for key, value in ep.items()}
                ep["reason"][-1] = 11
                ep["event"][-1, 4] = False
                n -= 1
            metrics = episode_metrics(ep, bank)
            if disturbance is not None and hasattr(disturbance, "report"):
                metrics["physical_recovery"] = disturbance.report(i, ep)
            if cvae_diagnostics:
                delta = ep["cvae_motion_error"]
                metrics["cvae_same_state"] = dict(
                    latent_mse=float(ep["cvae_latent_mse"].mean()),
                    action_rmse={name: float(np.sqrt(np.mean(delta[:, group]**2)))
                                 for name, group in ACTION_GROUPS.items() if name != "jaw"},
                )
                stance = ep["pre_wheel_contact"].astype(bool)
                turn = ep["cvae_turn"].astype(bool)
                diagonal = ((stance[:, 0] == stance[:, 3]) & (stance[:, 1] == stance[:, 2])
                            & (stance.sum(-1) == 2))
                metrics["turn_gait"] = dict(frames=int(turn.sum()),
                    diagonal_fraction=float(diagonal[turn].mean()) if turn.any() else None,
                    four_wheel_fraction=float((stance[turn].sum(-1) == 4).mean()) if turn.any() else None,
                    wheel_clearance_m=float(ep["cvae_clearance"][turn].max()) if turn.any() else None)
                slipping = stance & turn[:, None]
                metrics["turn_gait"]["lateral_slip_rms_m_s"] = (
                    float(np.sqrt(np.mean(ep["cvae_lateral_slip"][slipping]**2))) if slipping.any() else None)
            if reference_gripper:
                metrics["gripper_control"] = ("student_position" if student_policy and not oracle_gripper
                                               else GRIPPER_CONTROL)
                if student_policy:
                    metrics["first_severe_deviation_s"] = (n * DT if metrics["end_reason"] in ("severe_tracking", "fall") else None)
                    metrics["effective_execution_s"] = n * DT
                    metrics["assist_hold"] = True
                    metrics["oracle_command"] = True
                    metrics["rsi_start"] = initial_snapshot is not None
                metrics["first_assisted_capture"] = bool(ep["assist"][ep["task"] == 0, 0].any())
                metrics["assisted_captures"] = int(ep["assist"][:, 0].sum())
                metrics["knee_rmse_rad"] = np.sqrt((ep["knee_error"] ** 2).mean(0)).tolist()
                reference = ep["knee_reference"]
                actual = reference + ep["knee_error"]
                metrics["knee_opposite_target_fraction"] = (ep["knee_target"] * reference < 0).mean(0).tolist()
                metrics["knee_opposite_actual_fraction"] = (actual * reference < 0).mean(0).tolist()
                metrics.update(reference_coverage_metrics(ep, row))
            metrics["early_tracking"] = {
                str(seconds): np.sqrt(
                    (ep["reference_errors"][: round(seconds / DT)] ** 2).mean(0)
                ).tolist()
                for seconds in (1, 3, 5)
            }
            metrics["early_velocity_tracking"] = {
                str(seconds): np.sqrt(
                    (ep["reference_velocity_error"][: round(seconds / DT)] ** 2).mean(0)
                ).tolist()
                for seconds in (1, 3, 5)
            }
            metrics["per_target"] = []
            for task in np.unique(ep["task"]):
                mask = ep["task"] == task
                metrics["per_target"].append(
                    {
                        "task": int(task),
                        "contact": bool(ep["next_state"][mask, CONTACT].astype(bool).all(-1).any()),
                        "assisted_capture": bool(ep["assist"][mask, 0].any()),
                        "lift": bool(ep["event"][mask, 1].any()),
                        "held": bool(ep["event"][mask, 2].any()),
                        "release": bool(ep["assist"][mask, 2].any()),
                        "placed": bool(ep["event"][mask, 3].any()),
                        "switched": bool(ep["switch"][mask].any()),
                    }
                )
            metrics["phase_steps"] = {
                str(phase): int((ep["phase"] == phase).sum()) for phase in range(7)
            }
            metrics["last_phase"] = int(ep["phase"][-1])
            metrics["min_tcp_to_first_ball_m"] = float(
                np.linalg.norm(
                    ep["state"][ep["task"] == 0, BALL] - ep["state"][ep["task"] == 0, TCP], axis=-1
                ).min()
            ) if (ep["task"] == 0).any() else None
            results.append({**row, **metrics, "motor_reconstruction": reconstruction})
            if traces or video:
                np.savez(output / f"{row['episode_id']:04d}.npz", **ep)
    finally:
        lane.close()
    return results


@torch.no_grad()
def evaluate(args):
    torch.set_num_threads(1)
    rows = cases(args)
    if not rows or (args.video and len(rows) != 1):
        raise ValueError("Select evaluation scenes, or exactly one scene for video")
    args.output.mkdir(parents=True, exist_ok=False)
    scenes = assets(args.controller)
    spec_lane = scenes.open(
        [Path(rows[0]["path"])], args.output / "scene.xml", args.cpus, with_tables=False
    )
    spec, signature = spec_lane.bank.execution_spec, spec_lane.bank.prior_identity["control"]
    spec_lane.close()
    dynamics = load_dynamics(args.dynamics, signature, spec, args.device)
    actor, saved = load_actor(
        args.weights,
        spec,
        dynamics,
        identity_for(args.controller, args.dynamics, signature),
        args.device,
    )
    actor.eval()
    results = []
    for offset in range(0, len(rows), args.batch):
        results.extend(
            physical_evaluate(
                scenes,
                actor,
                dynamics,
                rows[offset : offset + args.batch],
                args.cpus,
                args.output,
                args.steps,
                video=args.video,
                traces=args.save_traces,
            )
        )
    write_json(
        args.output / "results.json",
        {
            "stage": saved["stage"],
            "input_contract": INPUT_CONTRACT,
            "assist_hold": True,
            "scenes": results,
        },
    )
    if args.video:
        from supermimic.sugarv2.learned_dynamics_view import visualize

        visualize(args.output, rows[0]["episode_id"])
    print(json.dumps({"score": score(results), "scenes": len(results)}), flush=True)


@torch.inference_mode()
def expert_branch(expert, shadow, snapshot, reward, horizon, history):
    restore(shadow, shadow.rows, snapshot, history=history)
    restore_reward(reward, shadow.rows, snapshot)
    original = shadow.state()
    start = tracking(original, shadow.bank.at(shadow.reference, shadow.frame))
    alive = torch.ones(shadow.count, dtype=torch.bool)
    success = torch.zeros_like(alive)
    first_motor = None
    for step in range(horizon):
        state = shadow.state()
        if step:
            history.push(physical_observation(state, shadow.last, shadow.floor))
        motor, _ = expert.command(shadow, state)
        if first_motor is None:
            first_motor = motor
        done, events = step_with_reward(shadow, state, motor, reward)
        success |= alive & events[-1]
        alive &= ~done
    finish = tracking(shadow.state(), shadow.bank.at(shadow.reference, shadow.frame))
    columns = [0, 1, 4, 6]
    floors = finish.new_tensor([0.08, 0.12, 0.08, 0.10])
    recovered = (finish[:, columns] <= torch.maximum(0.9 * start[:, columns], floors)).all(-1)
    credible = alive & recovered
    return first_motor, success | credible, credible


def capture_reward(reward, rows):
    return {
        "rim_rewarded": reward.cleared[rows].clone(),
        "basket_touched": reward.touched_basket[rows].clone(),
    }


def restore_reward(reward, rows, snapshot):
    reward.cleared[rows] = snapshot["rim_rewarded"]
    reward.touched_basket[rows] = snapshot["basket_touched"]


def step_with_reward(lane, state, motor, reward):
    gate, last = lane.gate, lane.last.clone()
    following, frame, done, switch, events, _ = lane.step(motor)
    stationary = lane.bank.stationary(lane.reference, frame, lane.gate)
    if lane.grasp_wait_step is not None:
        stationary = lane.grasp_wait_step.frozen
        if lane.basket_wait_step is not None:
            stationary = stationary | lane.basket_wait_step.frozen
    reward(
        state,
        following,
        lane.reference,
        frame,
        gate,
        motor,
        last,
        events,
        done,
        switch,
        stationary=stationary,
    )
    return done, events


@torch.inference_mode()
def dagger(args):
    torch.set_num_threads(1)
    expert = Demonstrations(args.controller, "cpu")
    identity = identity_for(
        args.controller, args.dynamics, expert.metadata["prior_identity"]["control"]
    )
    args.output.mkdir(parents=True, exist_ok=False)
    rows = balanced_layouts(args.clean, "train", args.per_count, args.seed, smoke=args.smoke)
    paths = [Path(row["path"]) for row in rows]
    lane = expert.open(paths, args.output / "teacher.xml", args.cpus, with_tables=False)
    shadow = None
    try:
        shadow = expert.open(paths, args.output / "expert.xml", args.cpus)
        reward = PhysicalTeacherReward(lane, expert.config.reward)
        expert_reward = PhysicalTeacherReward(shadow, expert.config.reward)
        spec, bank = lane.bank.execution_spec, lane.bank
        dynamics = load_dynamics(args.dynamics, identity["control"], spec, args.device)
        actor, _ = load_actor(args.weights, spec, dynamics, identity, args.device)
        actor.eval()
        control = TeacherControl(actor, dynamics, spec, lane.count)
        shadow_history = ObservationHistory(shadow.count)
        trajectory = []
        lengths = torch.zeros(lane.count, dtype=torch.long)
        seen, kept, snapshots, records, alive = (
            0,
            [],
            [],
            [],
            torch.ones(lane.count, dtype=torch.bool),
        )
        for t in range(args.steps):
            state, last = lane.state(), lane.last.clone()
            values = control.condition(bank, state, last, lane.reference, lane.frame, lane.gate)
            trajectory.append(values[0][:, -1].clone())
            lengths += alive
            raw = actor(*(x.to(args.device) for x in values)).cpu()
            motor, _ = control.execute(raw, state)
            if t % args.query_every == 0:
                snapshot = capture(lane, lane.rows, history=control.history) | capture_reward(
                    reward, lane.rows
                )
                target, credible, continuing = expert_branch(
                    expert, shadow, snapshot, expert_reward, args.recovery_steps, shadow_history
                )
                seen += int(alive.sum())
                valid = alive & credible
                labels, _, _ = supervision(
                    bank, state, last, lane.reference, lane.frame, lane.gate, target, dynamics, spec
                )
                kept.append(tuple(x[valid].cpu() for x in labels))
                if (alive & continuing).any():
                    ready = shadow.rows[alive & continuing]
                    snapshots.append(
                        capture(shadow, ready, history=shadow_history)
                        | capture_reward(expert_reward, ready)
                    )
                if valid.any():
                    records.append(
                        {
                            "state": state[valid],
                            "last_motor": last[valid],
                            "expert_motor": target[valid],
                            "executed_motor": motor[valid],
                            "episode_id": lane.rows[valid],
                            "reference_frame": lane.frame[valid],
                            "control_step": torch.full_like(lane.rows[valid], t),
                        }
                    )
            done, _ = step_with_reward(lane, state, motor, reward)
            alive &= ~done
            if not alive.any():
                break
        accepted = sum(len(batch[0]) for batch in kept)
        if accepted:
            queries = {name: torch.cat([row[name] for row in records]) for name in records[0]}
            dense = torch.stack(trajectory, dim=1)
            starts = lengths.cumsum(0) - lengths
            history_rows = starts[queries["episode_id"]] + queries["control_step"]
            item = write_shard(
                args.output,
                "online",
                [torch.cat(x) for x in zip(*kept, strict=True)],
                lengths.tolist(),
                observations=torch.cat(
                    [dense[i, :length] for i, length in enumerate(lengths.tolist())]
                ).numpy(),
                history_rows=history_rows.numpy(),
            )
            save_checkpoint(
                args.output / "queries.pt",
                input_contract=INPUT_CONTRACT,
                paths=[str(p.resolve()) for p in paths],
                data=queries,
            )
        if snapshots:
            save_checkpoint(
                args.output / "snapshots.pt",
                input_contract=INPUT_CONTRACT,
                identity=identity,
                paths=[str(p.resolve()) for p in paths],
                data={name: torch.cat([row[name] for row in snapshots]) for name in snapshots[0]},
            )
        write_json(
            args.output / "manifest.json",
            {
                "identity": identity,
                "input_contract": INPUT_CONTRACT,
                "data_fields": [list(field) for field in DATA_FIELDS],
                "layouts": {row["layout"]: "train" for row in rows},
                "splits": {"train": [item] if accepted else []},
                "queries": seen,
                "kept": accepted,
                "teacher_steps": t + 1,
                "expert_recovery_steps_per_query": args.recovery_steps,
                "assist_hold": True,
            },
        )
        print(json.dumps({"queries": seen, "kept": accepted, "teacher_steps": t + 1}), flush=True)
    finally:
        if shadow is not None:
            shadow.close()
        lane.close()
