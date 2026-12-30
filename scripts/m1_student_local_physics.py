"""Real same-state rollouts for the M1 local-learning diagnostic."""

import itertools
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from audit_m1_student_rotation import reference_turns
from summarize_m1_student_rotation import alternations, support

from supermimic.kinematics.rotations import heading_yaw, wrap_to_pi
from supermimic.sugarv2.command_latent import ACTION_GROUPS, ObservationHistory
from supermimic.sugarv2.command_latent_rollout import restore, restore_reward
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, PLACE, TASK
from supermimic.sugarv2.student_dagger_train import (
    SevereTracking,
    healthy,
    open_lane,
    packed_inputs,
    physical_snapshot,
    query_teacher,
    safe_snapshot_rows,
    tracking_offsets,
)
from supermimic.sugarv2.student_rsi import (
    CONTACT_BITS,
    RecoveryWindow,
    dynamic_snapshot,
    verify_labels,
)
from supermimic.sugarv2.tracking_control import reference_gripper_motion
from supermimic.sugarv2.tracking_reward import ReferenceTrackingReward
from supermimic.sugarv2.tracking_rsi import phases
from supermimic.sugarv2.tracking_validity import PhysicsMonitor, finite_rows

MAX_STEPS = 300
LEGS = list(ACTION_GROUPS["leg"])


def diagnostic_candidates(entries, catalogue, *, references=None, plan=None):
    refs = references if references is not None else [
        reference_turns(Path(row["path"])) for row in catalogue
    ]
    candidates = []
    for serial, entry in entries.items():
        snap = entry["snapshot"]
        clip, frame, target = (entry[key] for key in ("clip", "frame", "target"))
        row = catalogue[clip]
        if (
            row["split"] != "train"
            or int(snap["reference"][0]) != clip
            or int(snap["gate"][0, TASK]) != target
        ):
            raise ValueError("Failure snapshot does not match the ordered training catalogue")
        if frame != int(snap["frame"][0]) or not bool(snap["history_ready"][0]):
            continue
        gate = snap["gate"][0]
        carrying = bool(gate[PLACE] and gate[ASSIST_ACTIVE])
        turns, plan = refs[clip]
        for turn in turns[carrying]:
            if frame < turn.first - 20 or not 65 <= turn.last - frame < MAX_STEPS:
                continue
            lo = max(frame, turn.first)
            pair = support(plan[lo : turn.last + 1].numpy())
            cuts = np.r_[0, np.flatnonzero(pair[1:] != pair[:-1]) + 1, len(pair)]
            swing = next(
                (
                    (lo + a, lo + b - 1)
                    for a, b in itertools.pairwise(cuts)
                    if pair[a] >= 0 and b - a >= 6
                ),
                None,
            )
            if swing is None:
                continue
            candidates.append(
                entry
                | {
                    "id": serial,
                    "episode": row["episode_id"],
                    "carry": carrying,
                    "direction": turn.sign,
                    "turn_first": turn.first,
                    "turn_last": turn.last,
                    "score_first": lo,
                    "entry": frame - turn.first <= 25,
                    "swing_first": int(swing[0]),
                    "swing_last": int(swing[1]),
                }
            )
            break
    if plan is None:
        plan = torch.nn.utils.rnn.pad_sequence([contact for _, contact in refs], batch_first=True)
    return candidates, plan


def summarize_rotation(case, trace, reason):
    frame = trace["reference_frame"].numpy()
    lo, hi = case["score_first"], case["turn_last"]
    ids = ((frame >= lo) & (frame <= hi) & trace["valid"].numpy()).nonzero()[0]
    first = (frame[ids] >= case["swing_first"]) & (frame[ids] <= case["swing_last"])
    covered = np.unique(frame[ids])
    coverage = len(covered) / (hi - lo + 1)
    stats = {
        "reason": reason,
        "steps": len(frame),
        "rotation_steps": len(ids),
        "window_frames": hi - lo + 1,
        "covered_frames": len(covered),
        "last_reference_frame": int(frame[-1]),
        "coverage": coverage,
        "reached_end": reason == "window_end" and coverage == 1.0,
        "completed": False,
        "first_swing_success": False,
        "alternations": 0,
        "yaw_rate_rmse_complete": None,
    }
    if not len(ids):
        return stats
    contact = trace["wheel_contact"][ids].numpy()
    planned = trace["planned_contact"][ids].numpy()
    clearance = trace["wheel_clearance"][ids].numpy()
    wanted = support(planned)
    lifted = (~planned & (clearance >= 0.002)).sum(-1) == 2
    first_ok = first & (support(contact) == wanted) & lifted
    first_pass = len(first_ok) >= 3 and bool(
        np.convolve(first_ok, np.ones(3), mode="valid").max() == 3
    )
    changes, longest = alternations(contact)
    yaw = trace["robot_state"][ids, 12] - trace["command"][ids, 2]
    yaw_rmse = float(yaw.square().mean().sqrt())
    stats.update(
        first_swing_success=first_pass,
        alternations=changes,
        longest_alternating_run=longest,
        actual_wheel_clearance_mm=(clearance.max(0) * 1000).tolist(),
        four_contact_fraction=float((contact.sum(-1) == 4).mean()),
        yaw_rate_rmse_observed=yaw_rmse,
        yaw_rate_rmse_complete=yaw_rmse if stats["reached_end"] else None,
        yaw_tracking_rmse_deg=float(trace["yaw_error"][ids].square().mean().sqrt().rad2deg()),
        yaw_tracking_max_deg=float(trace["yaw_error"][ids].abs().max().rad2deg()),
    )
    stats["completed"] = stats["reached_end"] and changes >= 2 and yaw_rmse <= 0.16
    return stats


@torch.inference_mode()
def rollout(
    args,
    original,
    catalogue,
    cases,
    plan,
    teacher,
    student,
    recovery,
    scene,
    *,
    detail=False,
    capture_student=False,
    verify=False,
    audit_capture=(),
):
    """Execute one policy per independent batch, with frozen Teacher queries as measurements."""
    with closing(open_lane(args, original, catalogue, scene, len(cases))) as lane:
        return rollout_in_lane(
            args,
            lane,
            cases,
            plan,
            teacher,
            student,
            recovery,
            detail=detail,
            capture_student=capture_student,
            verify=verify,
            audit_capture=audit_capture,
        )


@torch.inference_mode()
def rollout_in_lane(
    args, lane, cases, plan, teacher, student, recovery, *, detail, capture_student, verify, audit_capture=()
):
    bank = lane.bank
    history = ObservationHistory(lane.count)
    reward = ReferenceTrackingReward(lane)
    termination = SevereTracking(lane, **recovery) if student is not None else None
    monitor = PhysicsMonitor(lane)
    snapshot = {
        key: torch.cat([case["snapshot"][key] for case in cases]) for key in cases[0]["snapshot"]
    }
    restore(lane, lane.rows, snapshot, history=history)
    restore_reward(reward, lane.rows, snapshot)
    lane.controls.copy_(snapshot["controls"])
    lane.io.write_control(lane.controls)
    if any("audit_warmstart" in case for case in cases):
        warm = torch.from_numpy(lane.backend._warm_view)
        for i, case in enumerate(cases):
            if "audit_warmstart" in case:
                warm[i].copy_(case["audit_warmstart"][0])
    measured = physical_snapshot(lane, history, reward, lane.rows)
    measured["end_reason"] = lane.end_reason
    for key, value in snapshot.items():
        torch.testing.assert_close(measured[key], value, rtol=0.0, atol=1e-6)
    codes = (lane.wheel_ground_contacts * CONTACT_BITS).sum(-1).tolist()
    changed = [
        c.get("contacts", -1) not in (-1, code) for c, code in zip(cases, codes, strict=True)
    ]
    alive = torch.ones(lane.count, dtype=torch.bool)
    ends = torch.tensor([case["turn_last"] for case in cases])
    targets = snapshot["gate"][:, TASK]
    reasons = ["budget"] * len(cases)
    output = [[] for _ in cases]
    captured = [{} for _ in cases]
    window = RecoveryWindow(lane.count) if verify else None
    if verify:
        window.reset(lane.rows, lane.frame, torch.ones_like(alive))
    for tick in range(125 if verify else MAX_STEPS):
        old_history, ready = history.window, history.ready.clone()
        state, clip, frame, gate, inputs = packed_inputs(lane, history, args.device, host=True)
        teacher_z, teacher_motion = query_teacher(
            teacher, bank, tuple(x.to(args.device) for x in inputs), clip, frame, gate
        )
        if tick == 0:
            verify_labels(
                teacher_z, teacher_motion, inputs[2], [(i, case) for i, case in enumerate(cases)]
            )
        if student is None:
            latent, motion = teacher_z, teacher_motion
        else:
            latent, motion, _ = student(*(x.to(args.device) for x in inputs[:3]))
            latent, motion = (
                latent.cpu(),
                reference_gripper_motion(motion.cpu(), bank, clip, frame, gate),
            )
        valid = finite_rows(*inputs, teacher_z, teacher_motion, latent, motion) & healthy(
            lane, state
        )
        tracking = tracking_offsets(bank, state, clip, frame)
        contacts = lane.wheel_ground_contacts.clone()
        if verify:
            window.observe(alive & valid, inputs[2], state[:, 12], contacts, tracking)
        else:
            ref = bank.at(clip, frame)
            yaw = wrap_to_pi(heading_yaw(state[:, 3:7]) - heading_yaw(ref[:, 3:7]))
            _, height, _ = bank.wheel_contact(state)
            values = {
                "reference_frame": frame,
                "command": inputs[2],
                "robot_state": state,
                "yaw_error": yaw,
                "wheel_contact": contacts,
                "wheel_clearance": height,
                "planned_contact": plan[clip, frame],
            }
            if detail:
                reference_qpos, _ = lane.reference_state(lane.rows, clip, frame)
                values.update(
                    history=inputs[0],
                    task=inputs[1],
                    teacher_latent=teacher_z,
                    teacher_motion=teacher_motion,
                    executed_latent=latent,
                    executed_motion=motion,
                    qpos=lane.qpos.clone(),
                    qvel=lane.qvel.clone(),
                    reference_qpos=reference_qpos,
                    reference_clip=clip,
                    ball_index=gate[:, TASK],
                    phase=phases(bank, clip, frame, gate),
                    tracking=tracking,
                )
            if tick in audit_capture:
                ids = (alive & valid & ready).nonzero().flatten()
                if len(ids):
                    current = dynamic_snapshot(lane, history, reward, ids, old_history, ready)
                    for j, i in enumerate(ids.tolist()):
                        captured[i][tick] = {
                            key: value[j:j + 1].clone() for key, value in current.items()
                        } | {"audit_warmstart": torch.from_numpy(lane.backend._warm_view[i:i + 1]).clone()}
            if capture_student:
                safe = safe_snapshot_rows(lane, state, valid & alive)
                safe &= (tracking <= tracking.new_tensor([0.13, 0.21, 0.12])).all(-1)
                ids = (safe & (ends - frame >= 55) & (gate[:, TASK] == targets)).nonzero().flatten()
                if tick and len(ids):
                    current = dynamic_snapshot(lane, history, reward, ids, old_history, ready)
                    for j, i in enumerate(ids.tolist()):
                        captured[i][tick] = {
                            key: value[j : j + 1].clone() for key, value in current.items()
                        }
        motor = motion_to_motor23(
            torch.where(valid[:, None], motion, teacher.decoder.action_center.cpu()),
            bank.execution_spec,
        )
        before = monitor.before()
        following, score_frame, done, switch, events, _ = lane.step(motor)
        warning, reset = monitor.after(before)
        valid &= healthy(lane, following) & ~warning & ~reset
        severe = (
            termination.observe(
                lane, state, following, clip, score_frame, gate, done, switch, valid
            )
            if termination is not None
            else torch.zeros_like(valid)
        )
        crossing = switch | (lane.gate[:, TASK] != targets)
        reached = frame >= ends
        finished = alive & (~valid | severe | done | crossing | reached)
        reason_code = torch.where(
            ~valid,
            1,
            torch.where(
                severe,
                2,
                torch.where(
                    done & ~events[-1], 3, torch.where(reached, 4, torch.where(crossing, 5, 6))
                ),
            ),
        )
        labels = (
            "budget",
            "invalid",
            "severe_tracking",
            "native_failure",
            "window_end",
            "task_switch",
            "task_done",
        )
        for i in finished.nonzero().flatten().tolist():
            reasons[i] = labels[int(reason_code[i])]
        if not verify:
            values["valid"] = valid.clone()
            for i in alive.nonzero().flatten().tolist():
                output[i].append({key: value[i].clone() for key, value in values.items()})
        alive &= ~finished
        if not alive.any():
            break
        if finished.any():
            rows = finished.nonzero().flatten()
            lane.reset(rows, reference=clip[rows], frame=torch.zeros_like(rows), jitter=False)
            history.reset(rows)
            if termination is not None:
                termination.reset(rows)
    if verify:
        return [
            bool(ok) and reason in ("budget", "window_end")
            for ok, reason in zip(window.recovered(lane.frame), reasons, strict=True)
        ]
    results = []
    for case, rows, reason, changed_sensor in zip(cases, output, reasons, changed, strict=True):
        trace = {key: torch.stack([row[key] for row in rows]) for key in rows[0]}
        assert torch.equal(trace["reference_frame"][0], case["snapshot"]["frame"][0])
        results.append(
            (
                summarize_rotation(case, trace, reason)
                | {"restore_contact_changed": changed_sensor},
                trace,
            )
        )
    return results, captured


def verify_student_rows(args, original, catalogue, cases, plan, teacher, recovery, entries, scene):
    if not entries:
        return set()
    passing = set()
    width = min(len(entries), 96)
    with closing(open_lane(args, original, catalogue, scene, width)) as lane:
        for start in range(0, len(entries), width):
            chunk = entries[start : start + width]
            jobs = [
                cases[i]
                | {
                    "snapshot": snap,
                    "first_z": trace["teacher_latent"][t : t + 1],
                    "first_motion": trace["teacher_motion"][t : t + 1],
                    "first_command": trace["command"][t : t + 1],
                }
                for i, t, snap, trace in chunk
            ]
            padded = jobs + [jobs[-1]] * (width - len(jobs))
            results = rollout_in_lane(
                args,
                lane,
                padded,
                plan,
                teacher,
                None,
                recovery,
                detail=False,
                capture_student=False,
                verify=True,
            )
            passing.update(
                (i, t) for (i, t, _, _), ok in zip(chunk, results[: len(jobs)], strict=True) if ok
            )
    return passing


def target_clearance(state, motion, bank):
    from supermimic.sugarv2.dynamic_wheels import wheel_contact_kinematics

    leg = motion[..., LEGS]
    _, height, _ = wheel_contact_kinematics(
        state[..., :13],
        leg,
        torch.zeros_like(leg),
        bank.tread,
        bank.signature[1],
        coefficients=bank.wheel_coefficients,
    )
    return height
