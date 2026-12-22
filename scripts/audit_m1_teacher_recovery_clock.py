#!/usr/bin/env python3
"""Paired physical takeovers with a bounded, opt-in pre-release clock."""

import argparse
from pathlib import Path

import numpy as np
import torch
from audit_m1_distillation_mechanism import (
    CLEAN,
    CONTROLLER,
    NEW_RUN,
    NEW_TEACHER,
    OLD_RUN,
    OLD_TEACHER,
    load_models,
    write,
)
from m1_recovery_reference_clock import ReleaseWaitClock, release_boundaries, release_geometry

from supermimic.kinematics.rotations import heading_yaw
from supermimic.sugarv2.ball_teacher import ASSIST_OPENING_M, BALL, TCP, Q
from supermimic.sugarv2.command_latent import (
    ObservationHistory,
    future_reference,
)
from supermimic.sugarv2.command_latent_data import assets, digest
from supermimic.sugarv2.command_latent_rollout import balanced_layouts, restore
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_reference import (
    ASSIST_ACTIVE,
    COMMAND,
    PLACE,
    REF_TCP,
    RELEASE,
    RELEASED,
    TASK,
    VELOCITIES,
)
from supermimic.sugarv2.dynamic_unilab import END_REASONS
from supermimic.sugarv2.student_dagger_train import (
    SevereTracking,
    healthy,
    open_lane,
    packed_inputs,
    physical_snapshot,
    query_teacher,
)
from supermimic.sugarv2.tracking_reward import ReferenceTrackingReward
from supermimic.sugarv2.tracking_rsi import PHASES, phases
from supermimic.sugarv2.tracking_validity import PhysicsMonitor

EPISODES = (541, 11, 588, 741, 352, 82, 789, 514)
NORMAL = (11, 741, 352, 514)
GROUPS = ("student", "old_original", "new_original", "old_wait", "new_wait")
THRESHOLDS = (25, 50, 75)


def reset_rows(lane, history, term, rows, refs):
    lane.reset(rows, reference=refs[rows], frame=torch.zeros_like(rows), jitter=False)
    history.reset(rows)
    term.reset(rows)


def capture_student(args, original, cases):
    lane = open_lane(args, original, cases, args.output / "capture_scene.xml", len(cases))
    try:
        _, students = load_models(args, lane)
        bank = lane.bank
        boundaries, opening, boundary_records = release_boundaries(bank)
        for row in boundary_records:
            row["episode"] = cases[row["clip"]]["episode_id"]
        history = ObservationHistory(lane.count)
        reward = ReferenceTrackingReward(lane)
        monitor = PhysicsMonitor(lane)
        term = SevereTracking(lane)
        refs = torch.arange(len(cases))
        reset_rows(lane, history, term, lane.rows, refs)
        alive = torch.ones(lane.count, dtype=torch.bool)
        samples, metadata, seen, terminal = [], [], set(), []
        for step in range(args.normal_steps):
            state = lane.state()
            clip, frame, gate = lane.reference, lane.frame, lane.gate
            ref = bank.at(clip, frame)
            err = (state[:, TCP] - ref[:, REF_TCP][:, :3]).norm(dim=-1)
            held = (
                alive
                & gate[:, PLACE].bool()
                & gate[:, ASSIST_ACTIVE].bool()
                & ~gate[:, RELEASED].bool()
            )
            stage = phases(bank, clip, frame, gate)
            for i in held.nonzero().flatten().tolist():
                task, f = int(gate[i, TASK]), int(frame[i])
                labels = ["lift"] + [str(mm) for mm in THRESHOLDS if err[i] > mm / 1000]
                if 0 <= int(opening[i, task]) - f <= 25:
                    labels.append("pre_release")
                # Also sample the loaded turn independently of the TCP thresholds.
                if int(stage[i]) == 5 and f >= int(bank.basket_turn_ends[i, task]) - 25:
                    labels.append("align")
                for label in labels:
                    key = (i, task, label)
                    if key in seen:
                        continue
                    seen.add(key)
                    sample = physical_snapshot(lane, history, reward, torch.tensor([i]))
                    sample["packed_state"] = state[i : i + 1].clone()
                    index = len(samples)
                    samples.append(sample)
                    metadata.append(
                        dict(
                            index=index,
                            source="new_student",
                            episode=cases[i]["episode_id"],
                            clip=i,
                            task=task,
                            group=label,
                            step=step,
                            frame=f,
                            phase=PHASES[int(stage[i])],
                            tcp_error_m=float(err[i]),
                            xy_error_m=float((state[i, :2] - ref[i, :2]).norm()),
                            boundary=int(boundaries[i, task]),
                            release_event=int(bank.events[i, task, RELEASE]),
                        )
                    )
            state, clip, frame, gate, inputs = packed_inputs(lane, history, args.device)
            _, motion, _ = students[1](*inputs[:3])
            before = monitor.before()
            following, rf, done, switch, events, _ = lane.step(
                motion_to_motor23(motion.cpu(), bank.execution_spec)
            )
            warning, native_reset = monitor.after(before)
            valid = healthy(lane, following) & ~warning & ~native_reset
            severe = term.observe(lane, state, following, clip, rf, gate, done, switch, valid)
            ending = alive & (done | severe | ~valid)
            for i in ending.nonzero().flatten().tolist():
                reason = (
                    "invalid"
                    if not valid[i]
                    else "severe"
                    if severe[i]
                    else END_REASONS[int(lane.end_reason[i])]
                )
                terminal.append(
                    dict(
                        episode=cases[i]["episode_id"],
                        step=step + 1,
                        reason=reason,
                        placements=int(lane.completed_balls[i].sum()),
                    )
                )
            alive &= ~ending
            if not alive.any():
                break
            reset_rows(lane, history, term, (~alive).nonzero().flatten(), refs)
        torch.save({"snapshots": samples, "metadata": metadata}, args.output / "snapshots.pt")
        write(args.output / "snapshots.json", metadata)
        write(args.output / "boundaries.json", boundary_records)
        write(args.output / "source_terminal.json", terminal)
        print(
            f"Captured {len(samples)} real Student snapshots from {len(cases)} layouts", flush=True
        )
        return samples, metadata, boundaries
    finally:
        lane.close()


def check_restore(lane, history, snapshot):
    restore(lane, lane.rows, snapshot, history=history)
    lane.controls.copy_(snapshot["controls"])
    lane.io.write_control(lane.controls)
    errors = {}
    for key in (
        "qpos",
        "qvel",
        "controls",
        "reference",
        "frame",
        "gate",
        "last",
        "eq_active",
        "eq_data",
    ):
        actual = getattr(lane, key)
        expected = snapshot[key]
        difference = (actual.to(torch.float64) - expected.to(torch.float64)).abs().max()
        errors[key] = float(difference)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-6)
    for key, value in history.capture(lane.rows).items():
        torch.testing.assert_close(value, snapshot[key], rtol=0.0, atol=0.0)
    errors["packed_state_max_abs"] = float((lane.state() - snapshot["packed_state"]).abs().max())
    return errors


def capture_row(lane, state, clip, frame, gate, motion, latent, inputs, clock):
    bank = lane.bank
    ref = bank.at(clip, frame)
    xy, rim = release_geometry(bank, state[:, BALL])
    target = bank.target(clip, gate)
    heading_delta = heading_yaw(state[:, 3:7]) - heading_yaw(ref[:, 3:7])
    data = dict(
        state=state,
        reference=ref,
        frame=frame,
        gate=gate,
        qpos=lane.qpos.clone(),
        qvel=lane.qvel.clone(),
        motion=motion,
        latent=latent,
        command=inputs[2].cpu(),
        task_input=inputs[1].cpu(),
        phase=phases(bank, clip, frame, gate),
        xy_error=(state[:, :2] - ref[:, :2]).norm(dim=-1),
        yaw_error=torch.atan2(heading_delta.sin(), heading_delta.cos()),
        tcp_error=(state[:, TCP] - ref[:, REF_TCP][:, :3]).norm(dim=-1),
        tcp_release_error=(
            state[:, TCP]
            - bank.at(clip, bank.events[clip, gate[:, TASK], RELEASE])[:, REF_TCP][:, :3]
        ),
        basket_margin=xy,
        rim_margin=rim,
        legal=(xy >= 0).all(-1) & (rim > 0) & gate[:, PLACE].bool(),
        anchor=lane.eq_data[lane.rows, lane.hold_ids[target], :3].clone(),
        connect=lane.eq_active[lane.rows, lane.hold_ids[target]].clone(),
        reference_jaw=bank.reference_jaw(clip, frame, gate).squeeze(-1),
        actual_jaw=state[:, Q][:, -2:].mean(-1),
        command_frame=bank.command_frame(clip, frame, gate),
        boundary=clock.boundary.clone(),
        waiting=clock.waiting.clone(),
        capped=clock.cap.clone(),
        wait_steps=clock.wait_steps.clone(),
        release_frame=bank.events[clip, gate[:, TASK], RELEASE],
    )
    return {k: v.cpu().numpy() for k, v in data.items()}


def simulate(args, original, cases, snapshots, metadata, boundaries, *, normal=False):
    groups = list(GROUPS[1:] if normal else GROUPS)
    if not args.adaptive_wait:
        groups = [g for g in groups if not g.endswith("_wait")]
    n = len(metadata)
    total = n * len(groups)
    folder = args.output / ("normal" if normal else "takeovers")
    folder.mkdir()
    lane = open_lane(args, original, cases, folder / "scene.xml", total)
    try:
        teachers, students = load_models(args, lane)
        base_bank = lane.bank
        history = ObservationHistory(total)
        term = SevereTracking(lane)
        monitor = PhysicsMonitor(lane)
        refs = torch.tensor([m["clip"] for m in metadata]).repeat(len(groups))
        if snapshots is not None:
            expanded = {k: torch.cat([s[k] for s in snapshots] * len(groups)) for k in snapshots[0]}
            restore_errors = check_restore(lane, history, expanded)
        else:
            reset_rows(lane, history, term, lane.rows, refs)
            restore_errors = {}
        write(folder / "restore_errors.json", restore_errors)
        enabled = torch.tensor([g.endswith("_wait") for g in groups]).repeat_interleave(n)
        clock = ReleaseWaitClock(base_bank, boundaries, enabled, max_steps=args.wait_steps)
        lane.bank = clock
        alive = torch.ones(total, dtype=torch.bool)
        trace_rows = []
        summaries = [None] * total
        events_seen = torch.zeros(
            (total, 3), dtype=torch.bool
        )  # legal geometry, release, placement
        waits = torch.zeros(total, dtype=torch.long)
        total_placements = torch.zeros(total, dtype=torch.long)
        initial_xy = (lane.state()[:, :2] - base_bank.at(lane.reference, lane.frame)[:, :2]).norm(
            dim=-1
        )
        initial_tcp = (
            lane.state()[:, TCP] - base_bank.at(lane.reference, lane.frame)[:, REF_TCP][:, :3]
        ).norm(dim=-1)
        xy_one_sec = torch.full_like(initial_xy, float("nan"))
        tcp_one_sec = xy_one_sec.clone()
        wait_start_tcp = xy_one_sec.clone()
        wait_last_tcp = xy_one_sec.clone()
        wait_start_xy = xy_one_sec.clone()
        wait_last_xy = xy_one_sec.clone()
        wait_start_margin = xy_one_sec.clone()
        wait_last_margin = xy_one_sec.clone()
        wait_resumed = torch.zeros(total, dtype=torch.bool)
        was_waiting = torch.zeros_like(alive)
        valid_counts = torch.zeros(total, dtype=torch.long)
        holding_error_sum = torch.zeros(total)
        holding_steps = torch.zeros(total, dtype=torch.long)
        budget = args.normal_steps if normal else args.branch_steps
        for step in range(budget):
            state = lane.state()
            clock.prepare(state, lane.reference, lane.frame, lane.gate)
            clock.cap &= alive
            clock.waiting &= alive
            clock.timeout &= alive
            # The bounded wait budget is a diagnostic terminal condition, without
            # changing the underlying physical drop/placement predicates.
            timeout = clock.timeout.clone()
            assert not timeout.any(), "Exhausted wait must terminate at the previous step"
            state, clip, frame, gate, inputs = packed_inputs(lane, history, args.device)
            motions, latents = [], []
            for group in groups:
                if group == "student":
                    z, motion, _ = students[1](*inputs[:3])
                    z, motion = z.cpu(), motion.cpu()
                else:
                    teacher = teachers[0 if group.startswith("old") else 1]
                    z, motion = query_teacher(teacher, clock, inputs, clip, frame, gate)
                start = len(motions) * n
                motions.append(motion[start : start + n])
                latents.append(z[start : start + n])
            motion, latent = torch.cat(motions), torch.cat(latents)
            row = capture_row(lane, state, clip, frame, gate, motion, latent, inputs, clock)
            # Verify entire input chain at each frozen step. All future pose samples
            # must equal the waiting pose, and all reference velocities must be zero.
            if clock.waiting.any():
                future, stopped = future_reference(
                    clock, state, clip, frame, gate, return_stopped=True
                )
                w = clock.waiting
                assert stopped[w].all()
                assert (future[w, :, COMMAND] == 0).all() and (future[w, :, VELOCITIES] == 0).all()
                assert (future[w, :, 7:13] == 0).all()
                torch.testing.assert_close(
                    future[w, :, :7], future[w, :1, :7].expand(-1, future.shape[1], -1)
                )
                assert (clock.command_frame(clip, frame, gate)[w] == frame[w]).all()
                assert (motion[w, -1] < ASSIST_OPENING_M).all()
                assert (inputs[2].cpu()[w, :3] == 0).all()
            if clock.cap.any():
                assert (
                    clock.command_frame(clip, frame, gate)[clock.cap] <= clock.boundary[clock.cap]
                ).all()
            held = alive & gate[:, ASSIST_ACTIVE].bool()
            xy = torch.from_numpy(row["xy_error"])
            tcp = torch.from_numpy(row["tcp_error"])
            margin = torch.from_numpy(row["basket_margin"]).min(-1).values
            legal = torch.from_numpy(row["legal"])
            events_seen[:, 0] |= held & legal
            holding_error_sum += torch.where(held, tcp, 0.0)
            holding_steps += held.long()
            new_wait = clock.waiting & ~was_waiting
            wait_start_tcp[new_wait & wait_start_tcp.isnan()] = tcp[
                new_wait & wait_start_tcp.isnan()
            ]
            wait_start_xy[new_wait & wait_start_xy.isnan()] = xy[new_wait & wait_start_xy.isnan()]
            wait_start_margin[new_wait & wait_start_margin.isnan()] = margin[
                new_wait & wait_start_margin.isnan()
            ]
            leaving_wait = was_waiting & ~clock.waiting & alive
            wait_resumed |= leaving_wait
            in_or_leaving = clock.waiting | leaving_wait
            wait_last_tcp[in_or_leaving], wait_last_xy[in_or_leaving] = (
                tcp[in_or_leaving],
                xy[in_or_leaving],
            )
            wait_last_margin[in_or_leaving] = margin[in_or_leaving]
            was_waiting = clock.waiting.clone()
            if step == 50:
                xy_one_sec[alive], tcp_one_sec[alive] = xy[alive], tcp[alive]
            before = monitor.before()
            following, rf, done, switch, events, _ = lane.step(
                motion_to_motor23(motion, base_bank.execution_spec)
            )
            warning, native_reset = monitor.after(before)
            valid = healthy(lane, following) & ~warning & ~native_reset
            valid_counts += (alive & valid & ~timeout).long()
            severe = term.observe(lane, state, following, clip, rf, gate, done, switch, valid)
            # Full-birth regression uses the Teacher's existing evaluation termination.
            if normal:
                severe.zero_()
            # Timeout is evaluated after exactly max_steps frozen steps below.
            waits += (alive & clock.waiting).long()
            timed_out = alive & clock.waiting & (clock.wait_steps >= args.wait_steps)
            post_xy, post_rim = release_geometry(base_bank, following[:, BALL])
            post_legal = (post_xy >= 0).all(-1) & (post_rim > 0)
            timed_out &= ~post_legal
            timeout |= timed_out
            assert (rf[alive] >= frame[alive]).all()
            if clock.cap.any():
                assert (rf[clock.cap] <= clock.boundary[clock.cap]).all()
            events_seen[:, 1] |= alive & lane.assist_step[:, 2]
            events_seen[:, 2] |= alive & events[3]
            total_placements += (alive & events[3]).long()
            placed = events[3]
            ending = alive & (
                done
                | severe
                | ~valid
                | timeout
                | (placed if not normal else torch.zeros_like(done))
            )
            if step + 1 == budget:
                ending |= alive
            row.update(
                next_frame=rf.numpy(),
                following=following.numpy(),
                assist=lane.assist_step.clone().numpy(),
                events=torch.stack(events, -1).numpy(),
                valid=valid.numpy(),
                alive=alive.numpy(),
                timeout=timeout.numpy(),
            )
            trace_rows.append(row)
            for i in ending.nonzero().flatten().tolist():
                group = groups[i // n]
                meta = metadata[i % n]
                reason = (
                    "invalid"
                    if not valid[i]
                    else "wait_timeout"
                    if timeout[i]
                    else "severe"
                    if severe[i]
                    else "placed"
                    if not normal and placed[i]
                    else END_REASONS[int(lane.end_reason[i])]
                    if done[i]
                    else "step_budget"
                )

                def optional(value):
                    return float(value[i]) if torch.isfinite(value[i]) else None

                summaries[i] = dict(
                    **meta,
                    policy=group,
                    steps=step + 1,
                    reason=reason,
                    legal=bool(events_seen[i, 0]),
                    release=bool(events_seen[i, 1]),
                    placed=bool(events_seen[i, 2]),
                    placements=int(total_placements[i]),
                    task_success=bool(events[4][i]),
                    drop=bool(lane.assist_step[i, 3]),
                    fall=bool(events[0][i]),
                    numerical_failure=not bool(valid[i]),
                    valid_steps=int(valid_counts[i]),
                    wait_steps=int(waits[i]),
                    resumed=bool(wait_resumed[i]),
                    initial_xy_m=float(initial_xy[i]),
                    initial_tcp_m=float(initial_tcp[i]),
                    xy_at_1s_m=optional(xy_one_sec),
                    tcp_at_1s_m=optional(tcp_one_sec),
                    last_xy_m=float(xy[i]),
                    last_tcp_m=float(tcp[i]),
                    mean_held_tcp_m=float(holding_error_sum[i] / holding_steps[i].clamp_min(1)),
                    wait_start_tcp_m=optional(wait_start_tcp),
                    wait_last_tcp_m=optional(wait_last_tcp),
                    wait_start_xy_m=optional(wait_start_xy),
                    wait_last_xy_m=optional(wait_last_xy),
                    wait_start_margin_m=optional(wait_start_margin),
                    wait_last_margin_m=optional(wait_last_margin),
                    final_margin_m=float(margin[i]),
                    final_frame=int(rf[i]),
                )
            alive &= ~ending
            if not alive.any():
                break
            reset_rows(lane, history, term, (~alive).nonzero().flatten(), refs)
            if step % 500 == 0:
                print(f"{folder.name}: {step} steps, {int(alive.sum())}/{total} active", flush=True)
        write(folder / "results.json", summaries)
        # Save per-control-step physical traces on every tested branch. Slicing
        # each branch to its terminal step excludes reset states.
        for i, result in enumerate(summaries):
            length = result["steps"]
            path = folder / f"{result['index']:03d}_{result['policy']}.npz"
            np.savez_compressed(
                path,
                **{
                    key: np.stack([row[key][i] for row in trace_rows[:length]])
                    for key in trace_rows[0]
                },
            )
        print(f"{folder.name}: {total} completed branches", flush=True)
        return summaries
    finally:
        lane.close()


@torch.no_grad()
def main(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    original = assets(CONTROLLER)
    catalog = balanced_layouts(CLEAN, "validation", 4, args.seed)
    cases = [r for r in catalog if r["episode_id"] in EPISODES]
    old_catalog = balanced_layouts(
        OLD_RUN.parent / "student_bc.VE5O70DU/demos", "validation", 4, args.seed
    )
    old = {r["episode_id"]: r for r in old_catalog}
    references = []
    for row in cases:
        ident = row["episode_id"]
        new_path, old_path = Path(row["path"]), Path(old[ident]["path"])
        hashes = {name: digest(new_path / name) for name in ("record.json", "episode.npz")}
        assert all(digest(old_path / name) == value for name, value in hashes.items())
        references.append(
            dict(
                episode=ident,
                balls=row["ball_count"],
                old=str(old_path),
                new=str(new_path),
                **hashes,
            )
        )
    paths = [
        OLD_TEACHER,
        NEW_TEACHER,
        OLD_RUN / "train/best.pt",
        NEW_RUN / "train/best.pt",
        CONTROLLER,
    ]
    write(
        args.output / "contract.json",
        dict(
            weights={str(path): digest(path) for path in paths},
            references=references,
            args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        ),
    )
    snapshots, metadata, boundaries = capture_student(args, original, cases)
    simulate(args, original, cases, snapshots, metadata, boundaries)
    normal = [
        dict(index=i, clip=i, episode=row["episode_id"], source="birth", group="birth", task=0)
        for i, row in enumerate(cases)
        if row["episode_id"] in NORMAL
    ]
    simulate(args, original, cases, None, normal, boundaries, normal=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--cpus", type=int, nargs="+", default=list(range(0, 20, 2)))
    p.add_argument("--adaptive-wait", action="store_true")
    p.add_argument("--wait-steps", type=int, default=250)
    p.add_argument("--branch-steps", type=int, default=2000)
    p.add_argument("--normal-steps", type=int, default=11100)
    args = p.parse_args()
    if min(args.wait_steps, args.branch_steps, args.normal_steps) < 1:
        p.error("Step budgets must be positive")
    main(args)
