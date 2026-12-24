#!/usr/bin/env python3
"""Compare physical recovery and paired motion-latent substitution at 50 Hz."""

import argparse
from dataclasses import fields
import json
from pathlib import Path
import shlex
import sys

import numpy as np
import torch

from audit_m1_distillation_mechanism import CLEAN, CONTROLLER, NEW_RUN, NEW_TEACHER, OLD_RUN, OLD_TEACHER
from supermimic.kinematics.rotations import heading_yaw, quat_apply_inverse
from supermimic.sugarv2.ball_teacher import ASSIST_OPENING_M, BALL, Q, TCP
from supermimic.sugarv2.command_latent import (
    ACTION_GROUPS, INPUT_CONTRACT, NETWORK_CONTRACT, ObservationHistory, normalize_inputs,
)
from supermimic.sugarv2.command_latent_data import assets, digest
from supermimic.sugarv2.command_latent_rollout import SNAPSHOT_FIELDS, restore
from supermimic.sugarv2.dynamic_control import jaw_slide, roll_pitch
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_reference import (
    ASSIST_ACTIVE, COMMAND, DT, GRASP_END, IMPACT, PLACE, PLACED, REF_TCP, RELEASED, TASK, TOOL,
)
from supermimic.sugarv2.dynamic_unilab import END_REASONS
from supermimic.sugarv2.learned_dynamics_data import episodes
from supermimic.sugarv2.student_dagger import LatentStudent, load_teacher, teacher_labels
from supermimic.sugarv2.student_dagger_train import (
    SevereTracking, healthy, open_lane, packed_inputs, physical_snapshot,
)
from supermimic.sugarv2.tracking_reward import ReferenceTrackingReward
from supermimic.sugarv2.tracking_validity import PhysicsMonitor

EPISODES = (541, 11, 588, 741, 352, 82, 789, 514)
OLD_BANK = OLD_RUN.parent / "student_bc.VE5O70DU/demos"
OLD_STATE = OLD_RUN / "train/checkpoint_00005220/state.pt"
PAIRS = ("old", "new")
POLICIES = ("student", "oracle_motion", "old_teacher", "new_teacher")
TEACHER_HASHES = (
    "bb883aec855d073188b04d56907ccac6561a671304811249e9fc95b7d9439bfa",
    "2ddc9142df785e70f30e0e3e595c666e5160d5b45e5a69941c2b58f744d0eaf2",
)
DIAGONALS = np.array([[1, 0, 0, 1], [0, 1, 1, 0]], dtype=bool)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_cases():
    catalogs = [
        {row["episode_id"]: row for row in episodes(bank) if row["split"] == "validation"}
        for bank in (OLD_BANK, CLEAN)
    ]
    cases, references = [], []
    for episode in EPISODES:
        old, new = (catalog[episode] for catalog in catalogs)
        names = ("record.json", "episode.npz")
        hashes = {name: digest(Path(new["path"]) / name) for name in names}
        assert hashes == {name: digest(Path(old["path"]) / name) for name in names}
        cases.append(new)
        references.append(dict(episode=episode, old=old["path"], new=new["path"], **hashes))
    return cases, references


def load_models(args, lane):
    teachers, students, identities = {}, {}, {}
    for pair, path, run in zip(PAIRS, (OLD_TEACHER, NEW_TEACHER), (OLD_RUN, NEW_RUN), strict=True):
        teacher, identity, _ = load_teacher(CONTROLLER, path, lane, args.device)
        saved = torch.load(run / "train/best.pt", map_location="cpu", weights_only=True)
        assert saved["identity"] == identity
        student = LatentStudent(teacher).to(args.device)
        student.load_state_dict(saved["student"])
        for key, value in student.decoder.state_dict().items():
            torch.testing.assert_close(value, teacher.decoder.state_dict()[key], rtol=0, atol=0)
        teachers[pair], students[pair], identities[pair] = teacher, student.eval(), identity
    assert identities["old"]["controller"] == identities["new"]["controller"]
    assert identities["old"]["control"] == identities["new"]["control"]
    return teachers, students, identities


def planned_contacts(bank):
    plan = torch.empty((bank.used, 4), dtype=torch.bool)
    for path, start, length in zip(bank.paths, bank.offset, bank.length, strict=True):
        with np.load(path / "episode.npz", allow_pickle=False) as archive:
            plan[start:start + length] = torch.from_numpy(archive["contact_mask"]).bool()
    return plan


def simulate(args, original, cases, folder, branches, snapshots=None, contract=None):
    folder.mkdir()
    lane = open_lane(args, original, cases, folder / "scene.xml", len(branches))
    try:
        teachers, students, identities = load_models(args, lane)
        bank = lane.bank
        if contract is not None:
            spec = bank.execution_spec
            contract.update(
                identities=identities,
                decoder_tensor_equality=dict.fromkeys(PAIRS, True),
                execution={field.name: value.tolist() if isinstance(value := getattr(spec, field.name),
                                                                        torch.Tensor) else value
                           for field in fields(spec)},
                grasp_wait_steps=bank.grasp_wait_steps,
                basket_wait_steps=bank.basket_wait_steps,
                basket_tolerance_rad=float(bank.basket_tolerance),
            )
            write(args.output / "contract.json", contract)
        plan = planned_contacts(bank)
        history = ObservationHistory(lane.count)
        reward = ReferenceTrackingReward(lane)
        monitor = PhysicsMonitor(lane)
        trackers = {}
        for pair in PAIRS:
            trackers[pair] = SevereTracking(lane, **saved_recovery(pair))
        refs = torch.tensor([row["clip"] for row in branches])
        out_of_birth = snapshots is not None
        initial_step = torch.zeros_like(refs)
        if out_of_birth:
            expanded = {key: torch.cat([snapshots[row["snapshot_id"]][key] for row in branches])
                        for key in snapshots[0]}
            expected_native = expanded["native_time"].flatten()
            initial_step = expanded["elapsed"].clone()
            restore(lane, lane.rows, expanded, history=history)
            lane.controls.copy_(expanded["controls"])
            lane.io.write_control(lane.controls)
            for pair, tracker in trackers.items():
                tracker.load_state_dict({key: expanded["severe_" + key] for key in tracker.state_dict()})
            errors = {}
            for key in (*SNAPSHOT_FIELDS, "qpos", "qvel", "controls"):
                actual = getattr(lane, key)
                errors[key] = float((actual.double() - expanded[key].double()).abs().max())
                torch.testing.assert_close(actual, expanded[key], rtol=0, atol=1e-6)
            for key, value in history.capture(lane.rows).items():
                torch.testing.assert_close(value, expanded[key], rtol=0, atol=0)
            restored_state = lane.state()
            errors["packed_state_max_abs"] = float((restored_state - expanded["packed_state"]).abs().max())
            errors["finger_contact_disagreement_rows"] = int(
                (restored_state[:, 70:72] != expanded["packed_state"][:, 70:72]).any(-1).sum()
            )
            errors["wheel_sensor_disagreement_rows"] = int(
                (lane.wheel_ground_contacts != expanded["wheel_contact"]).any(-1).sum()
            )
            errors["native_time_max_abs_s"] = float((monitor.time.flatten() - expected_native).abs().max())
            write(folder / "restore.json", errors)
        else:
            lane.reset(lane.rows, reference=refs, frame=torch.zeros_like(refs), jitter=False)

        indices = {(pair, policy): torch.tensor(
            [i for i, row in enumerate(branches) if (row["pair"], row["policy"]) == (pair, policy)],
            dtype=torch.long,
        ) for pair in PAIRS for policy in POLICIES}
        source_ids = {(int(row["clip"]), row["pair"]): i for i, row in enumerate(branches)
                      if row["policy"] == "student"}
        seen, samples, sample_meta = set(), [], []
        record, fixed = [], []
        alive = torch.ones(lane.count, dtype=torch.bool)
        lengths = torch.zeros_like(refs)
        reasons = torch.zeros_like(refs)
        for step in range(args.steps):
            pre_state = lane.state()
            if not out_of_birth:
                sample_birth(lane, pre_state, history, reward, monitor, trackers, source_ids,
                             alive, plan, step, seen, samples, sample_meta)
            state, clip, frame, gate, packed = packed_inputs(lane, history, args.device)
            target_ref = bank.at(clip, frame)
            motion = torch.empty((lane.count, 23))
            student_motion = torch.empty_like(motion)
            paired_motion = torch.empty_like(motion)
            student_z = torch.empty((lane.count, 64))
            paired_z = torch.empty_like(student_z)
            used_z = torch.empty_like(student_z)
            for pair in PAIRS:
                student, teacher = students[pair], teachers[pair]
                for policy in POLICIES:
                    ids = indices[pair, policy]
                    if not len(ids):
                        continue
                    inputs = tuple(value[ids] for value in packed)
                    history_input, task, command, _ = inputs
                    sz, sm, _ = student(history_input, task, command)
                    tz, tm = teacher_labels(teacher, bank, *inputs, clip[ids], frame[ids], gate[ids])
                    student_z[ids], paired_z[ids] = sz.cpu(), tz.cpu()
                    student_motion[ids], paired_motion[ids] = sm.cpu(), tm.cpu()
                    z, applied = sz, sm
                    if policy == "oracle_motion":
                        z = tz
                        decoded = student.decoder(history_input, task, command, z)
                        torch.testing.assert_close(decoded[..., :-1], tm[..., :-1], rtol=0, atol=0)
                        applied = torch.cat((decoded[..., :-1], sm[..., -1:]), dim=-1)
                    elif policy.endswith("teacher"):
                        controlling = teachers[policy.split("_")[0]]
                        if controlling is teacher:
                            z, applied = tz, tm
                        else:
                            z, applied = teacher_labels(
                                controlling, bank, *inputs, clip[ids], frame[ids], gate[ids]
                            )
                    motion[ids], used_z[ids] = applied.cpu(), z.cpu()
                    if not out_of_birth and step % 3 == 0 and policy in ("student", pair + "_teacher"):
                        save_fixed(fixed, pair, policy, ids, alive, bank, plan, clip, frame, gate,
                                   inputs, student.decoder, sz, tz, sm, tm)
            motor = motion_to_motor23(motion, bank.execution_spec)
            row = trace_row(lane, state, target_ref, clip, frame, gate, plan, packed[2].cpu())
            local = quat_apply_inverse(state[:, TOOL], state[:, BALL] - state[:, TCP])
            executed_jaw = jaw_slide(motor[:, -1])
            eligible = ~gate[:, [PLACE, PLACED, RELEASED, ASSIST_ACTIVE]].bool().any(-1)
            gap = local[:, 0].abs() <= state[:, Q][:, -2:].mean(-1).maximum(executed_jaw)
            row.update(motion=motion, motor23=motor, student_latent=student_z, teacher_latent=paired_z,
                       executed_latent=used_z, student_motion=student_motion, paired_teacher_motion=paired_motion,
                       executed_jaw=executed_jaw, eligible=eligible, gap_ok=gap,
                       joint_capture_eligible=eligible & gap & (local.norm(dim=-1) <= .045)
                       & (executed_jaw < ASSIST_OPENING_M))
            before = monitor.before()
            following, scored_frame, done, switch, events, _ = lane.step(motor)
            warning, reset = monitor.after(before)
            valid = healthy(lane, following) & ~warning & ~reset
            severe = torch.zeros_like(alive)
            for pair, tracker in trackers.items():
                flagged = tracker.observe(lane, state, following, clip, scored_frame, gate, done, switch, valid)
                for policy in ("student", "oracle_motion"):
                    ids = indices[pair, policy]
                    severe[ids] = flagged[ids]
            end = lane.end_reason.clone()
            end[severe] = 10
            end[~valid] = 11
            lift = events[1] & valid
            ending = alive & (done | severe | ~valid | (lift if out_of_birth else False))
            lift_only = lift & ~done & ~severe & valid
            if out_of_birth:
                end[lift_only] = len(END_REASONS)
            reasons[ending] = end[ending]
            lengths += alive.long()
            row.update(
                events=torch.stack(events, -1), valid=valid, assist=lane.assist_step.clone(),
                post_connect=lane.eq_active.clone(), next_frame=lane.frame.clone(),
                following=following, reason=end,
            )
            record.append({key: value.numpy() for key, value in row.items()})
            alive &= ~ending
            if not alive.any():
                break
            if ending.any():
                ids = ending.nonzero().flatten()
                lane.reset(ids, reference=refs[ids], frame=torch.zeros_like(ids), jitter=False)
                history.reset(ids)
                for tracker in trackers.values():
                    tracker.reset(ids)
            if step % 1000 == 0:
                print(f"{folder.name}: step {step}, {int(alive.sum())}/{lane.count} active", flush=True)

        arrays = {key: np.stack([row[key] for row in record]) for key in record[0]}
        results = []
        for i, (meta, length, reason) in enumerate(zip(branches, lengths.tolist(), reasons.tolist(), strict=True)):
            trace = {key: value[:length, i] for key, value in arrays.items()}
            trace["time_s"] = np.arange(length) * DT
            trace["source_time_s"] = (int(initial_step[i]) + np.arange(length)) * DT
            filename = f"{i:03d}_{meta['episode']}_{meta['pair']}_{meta['policy']}.npz"
            np.savez_compressed(folder / filename, **trace)
            results.append(meta | summarize(trace, (*END_REASONS, "lift")[reason]) | dict(trace=filename))
        write(folder / "results.json", results)
        if not out_of_birth:
            torch.save(samples, args.output / "snapshots.pt")
            write(args.output / "snapshots.json", sample_meta)
            torch.save(fixed, args.output / "fixed_inputs.pt")
        return results, samples, sample_meta
    finally:
        lane.close()


def saved_recovery(pair):
    run = OLD_RUN if pair == "old" else NEW_RUN
    return torch.load(run / "train/best.pt", map_location="cpu", weights_only=True).get("recovery", {})


def sample_birth(lane, state, history, reward, monitor, trackers, sources, alive, plan,
                 step, seen, snapshots, metadata):
    bank = lane.bank
    clip, frame, gate = lane.reference, lane.frame, lane.gate
    ref = bank.at(clip, frame)
    marks = bank.events[clip, gate[:, TASK]]
    xy = (state[:, :2] - ref[:, :2]).norm(dim=-1)
    yaw = heading_yaw(state[:, 3:7]) - heading_yaw(ref[:, 3:7])
    yaw = torch.atan2(yaw.sin(), yaw.cos()).abs()
    tcp = (state[:, TCP] - ref[:, REF_TCP][:, :3]).norm(dim=-1)
    distance = (state[:, TCP] - state[:, BALL]).norm(dim=-1)
    contact_plan = plan[bank.offset[clip] + frame]
    turn = (ref[:, COMMAND][:, 2].abs() >= .20) & ~contact_plan.all(-1)
    for (_, pair), i in sources.items():
        if not alive[i] or gate[i, TASK] or gate[i, PLACE] or gate[i, ASSIST_ACTIVE]:
            continue
        onset = bool(turn[i])
        deviation = onset and (float(xy[i]) >= .03 or float(yaw[i]) >= .06)
        offset = int(frame[i] - marks[i, IMPACT])
        labels = []
        if onset:
            labels.append("turn_start")
        if deviation:
            # Keep onset and deviation at distinct control ticks.
            labels.append("turn_deviation")
        if -50 <= offset < -5 and tcp[i] >= .025:
            labels.append("pregrasp_deviation")
        if -5 <= offset and frame[i] <= marks[i, GRASP_END]:
            labels.append("grasp_window")
        for label in labels:
            key = (i, label)
            if key in seen:
                continue
            seen.add(key)
            ids = torch.tensor([i])
            sample = physical_snapshot(lane, history, reward, ids)
            sample.update(packed_state=state[ids], native_time=monitor.time[ids].reshape(1),
                          wheel_contact=lane.wheel_ground_contacts[ids])
            for name, value in trackers[pair].state_dict().items():
                sample["severe_" + name] = value[ids].clone()
            metadata.append(dict(
                snapshot_id=len(snapshots), pair=pair, clip=int(clip[i]), episode=EPISODES[clip[i]],
                label=label, step=step, frame=int(frame[i]), impact_offset=offset,
                xy_mm=float(xy[i] * 1000), yaw_deg=float(torch.rad2deg(yaw[i])),
                tcp_reference_mm=float(tcp[i] * 1000), tcp_ball_mm=float(distance[i] * 1000),
            ))
            snapshots.append(sample)
            break


def trace_row(lane, state, ref, clip, frame, gate, plan, command):
    _, clearance, slip = lane.bank.wheel_contact(state)
    _, ref_clearance, _ = lane.bank.wheel_contact(ref)
    yaw = heading_yaw(state[:, 3:7]) - heading_yaw(ref[:, 3:7])
    target = lane.bank.target(clip, gate)
    return dict(
        state=state, reference=ref, qpos=lane.qpos.clone(), qvel=lane.qvel.clone(),
        frame=frame, gate=gate, task=gate[:, TASK], command=command,
        command_frame=lane.bank.command_frame(clip, frame, gate),
        xy_error=(state[:, :2] - ref[:, :2]).norm(dim=-1),
        yaw_error=torch.atan2(yaw.sin(), yaw.cos()), tilt_error=(roll_pitch(state[:, 3:7])
                                                               - roll_pitch(ref[:, 3:7])).norm(dim=-1),
        tcp_reference_error=(state[:, TCP] - ref[:, REF_TCP][:, :3]).norm(dim=-1),
        tcp_ball_distance=(state[:, TCP] - state[:, BALL]).norm(dim=-1),
        yaw_rate=state[:, 12], reference_yaw_rate=command[:, 2],
        planned_contact=plan[lane.bank.offset[clip] + frame],
        wheel_clearance=clearance, reference_clearance=ref_clearance, wheel_slip=slip,
        wheel_contact=lane.wheel_ground_contacts.clone(),
        connect=lane.eq_active[lane.rows, lane.hold_ids[target]].clone(),
        target_ball=target, last_motor23=lane.last.clone(),
    )


def rms(x):
    return float(np.sqrt(np.square(x).mean())) if x.size else None


def summarize(trace, reason):
    valid = trace["valid"]
    time = trace["time_s"]
    grasp = valid & (trace["task"] == 0)
    pregrasp = grasp & trace["eligible"]
    capture = grasp & trace["assist"][:, 0]
    lift = grasp & trace["events"][:, 1]
    if capture.any():
        assert trace["joint_capture_eligible"][capture].all()
        assert trace["post_connect"][capture, trace["target_ball"][capture]].all()
    distance = trace["tcp_ball_distance"]
    inside = pregrasp & (distance <= .045)
    turn = valid & (np.abs(trace["reference_yaw_rate"]) >= .20)
    planned_swing = ~trace["planned_contact"]
    gait = turn & planned_swing.any(-1)
    in_contact = trace["wheel_contact"]
    airborne = ~in_contact & (trace["wheel_clearance"] > .003)
    entries = airborne & ~np.r_[np.zeros((1, 4), dtype=bool), airborne[:-1]]
    landing_edges = np.diff(np.pad((airborne & gait[:, None]).astype(np.int8), ((1, 1), (0, 0))), axis=0)
    phases = (in_contact[:, None, :] == DIAGONALS).all(-1) & gait[:, None]
    phases &= (airborne[:, None, :] | DIAGONALS).all(-1)
    groups = np.where(phases)[1]
    switches = np.count_nonzero(np.diff(groups))
    roll = trace["tilt_error"]
    xy = trace["xy_error"]
    yaw = np.abs(trace["yaw_error"])
    settled = valid & (xy <= .03) & (yaw <= .06) & (roll <= .10)
    stable = np.convolve(settled, np.ones(10, dtype=int), mode="valid") == 10 if len(settled) >= 10 else []
    short = {}
    for name, values in (("xy_mm", xy * 1000), ("yaw_deg", np.degrees(yaw)),
                         ("tcp_reference_mm", trace["tcp_reference_error"] * 1000),
                         ("tcp_ball_mm", distance * 1000)):
        short[name] = [float(values[index]) if index < len(values) and valid[index] else None
                       for index in (0, 25, 50)]
    return dict(
        steps=len(time), reason=reason, placements=int((trace["events"][:, 3] & valid).sum()),
        task_success=bool((trace["events"][:, 4] & valid).any()),
        first_capture=bool(capture.any()), first_lift=bool(lift.any()),
        first_capture_s=float(time[capture][0]) if capture.any() else None,
        first_lift_s=float(time[lift][0] + DT) if lift.any() else None,
        first_inside_45_mm=bool(inside.any()),
        first_tcp_ball_min_mm=float(distance[pregrasp].min() * 1000) if pregrasp.any() else None,
        first_capture_geometry_steps=int((pregrasp & trace["joint_capture_eligible"]).sum()),
        post_lift_drop=bool((trace["assist"][:, 3] & valid).any()),
        tcp_tracking_rmse_mm=rms(trace["tcp_reference_error"][valid] * 1000),
        turn_xy_rmse_mm=rms(xy[turn] * 1000), turn_yaw_rmse_deg=rms(np.degrees(yaw[turn])),
        turn_yaw_rate_rmse_rad_s=rms((trace["yaw_rate"] - trace["reference_yaw_rate"])[turn]),
        turn_ground_slip_rms_m_s=rms(trace["wheel_slip"][turn[:, None] & in_contact]),
        settled_s=float(time[np.flatnonzero(stable)[0]] + 9 * DT) if np.any(stable) else None,
        short_errors_0_05_1s=short, gait_steps=int(gait.sum()),
        gait_contact_agreement=float((in_contact[gait] == trace["planned_contact"][gait]).mean())
        if gait.any() else None,
        gait_four_contact_fraction=float(in_contact[gait].all(-1).mean()) if gait.any() else None,
        gait_airborne_samples=int((airborne & gait[:, None]).sum()),
        gait_swing_recall=float(airborne[gait[:, None] & planned_swing].mean()) if gait.any() else None,
        gait_diagonal_fraction=float(phases[gait].any(-1).mean()) if gait.any() else None,
        gait_diagonal_switches=int(switches),
        gait_swing_entries=(entries & gait[:, None]).sum(0).tolist(),
        gait_swing_duration_s=[
            ((np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)) * DT).tolist()
            for edges in landing_edges.T
        ],
    )


def save_fixed(records, pair, policy, ids, alive, bank, plan, clip, frame, gate,
               inputs, decoder, student_z, teacher_z, student_motion, teacher_motion):
    ref = bank.at(clip[ids], frame[ids])
    contact = plan[bank.offset[clip[ids]] + frame[ids]]
    diagonal = (contact[:, None, :] == torch.from_numpy(DIAGONALS)).all(-1)
    keep = alive[ids] & diagonal.any(-1) & (ref[:, COMMAND][:, 2].abs() >= .20)
    if not keep.any():
        return
    history, task, command, _ = (value[keep] for value in inputs)
    normalized = torch.cat((
        normalize_inputs(history, decoder.obs_center, decoder.obs_scale).flatten(-2),
        normalize_inputs(task, 0., decoder.task_scale),
        normalize_inputs(command, 0., decoder.command_scale),
    ), dim=-1)
    track = ids[keep]
    records.append(dict(
        pair=pair, policy=policy, features=normalized.cpu(), phase=diagonal[keep, 1].long(),
        track=track, frame=frame[track], task=gate[track, TASK], clip=clip[track],
        student_z=student_z[keep].cpu(), teacher_z=teacher_z[keep].cpu(),
        student_motion=student_motion[keep].cpu(), teacher_motion=teacher_motion[keep].cpu(),
    ))


def main(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "command.sh").write_text(shlex.join(["python", *sys.argv]) + "\n")
    cases, references = load_cases()
    weights = {str(path): digest(path) for path in (CONTROLLER, OLD_TEACHER, NEW_TEACHER, OLD_STATE,
                                                   OLD_RUN / "train/best.pt", NEW_RUN / "train/best.pt")}
    assert tuple(weights[str(path)] for path in (OLD_TEACHER, NEW_TEACHER)) == TEACHER_HASHES
    contract = dict(weights=weights, references=references, input=INPUT_CONTRACT, network=NETWORK_CONTRACT,
                    control_hz=1 / DT, recovery={pair: saved_recovery(pair) for pair in PAIRS},
                    action_groups={key: list(value) for key, value in ACTION_GROUPS.items()},
                    new_teacher_resolved=str(NEW_TEACHER.resolve()))
    original = assets(CONTROLLER)
    birth = [dict(pair=pair, policy=policy, clip=clip, episode=row["episode_id"])
             for pair in PAIRS for policy in ("student", "oracle_motion", pair + "_teacher")
             for clip, row in enumerate(cases)]
    full, snapshots, metadata = simulate(args, original, cases, args.output / "birth", birth,
                                         contract=contract)
    local = [meta | {"policy": policy} for policy in POLICIES for meta in metadata]
    takeovers, _, _ = simulate(args, original, cases, args.output / "takeovers", local, snapshots)
    count = sum(row["reason"] == "step_budget" for row in full + takeovers)
    print(f"Completed {len(full)} birth and {len(takeovers)} takeover branches, {count} budget endings.",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--cpus", type=int, nargs="+", default=list(range(0, 20, 2)))
    parser.add_argument("--steps", type=int, default=11100)
    with torch.no_grad():
        main(parser.parse_args())
