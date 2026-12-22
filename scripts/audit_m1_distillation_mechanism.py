#!/usr/bin/env python3
"""Paired real-physics trace and fixed-input distillation diagnostics."""

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
import torch

from supermimic.sugarv2.ball_teacher import BALL, TCP, Q
from supermimic.sugarv2.command_latent import ACTION_GROUPS, ObservationHistory
from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts, restore
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_reference import (
    ASSIST_ACTIVE,
    PLACE,
    RELEASE,
    TASK,
)
from supermimic.sugarv2.dynamic_unilab import END_REASONS
from supermimic.sugarv2.student_dagger import LatentStudent, imitation_loss, load_teacher
from supermimic.sugarv2.student_dagger_train import (
    SevereTracking,
    healthy,
    open_lane,
    packed_inputs,
    physical_snapshot,
    query_teacher,
)
from supermimic.sugarv2.tracking_reward import ReferenceTrackingReward, rotation_error_squared
from supermimic.sugarv2.tracking_rsi import PHASES, phases
from supermimic.sugarv2.tracking_validity import PhysicsMonitor

LOGS = Path("logs/m1_multiball")
CONTROLLER = LOGS / "ppo_b120.QMkruPLP/train/teacher_1300.pt"
OLD_RUN = LOGS / "student_dagger_formal_20261221_144416"
NEW_RUN = LOGS / "student_latest_teacher_20261222_103611"
OLD_TEACHER = LOGS / "tracking_only_reward.yhbSXyol/C/final/teacher.pt"
NEW_TEACHER = LOGS / "phase_replay_teacher_20261221_193804/teacher_2/best/teacher.pt"
CLEAN = LOGS / "phase_replay_teacher_20261221_193804/rolled_bank"
MODES = ("old_teacher", "new_teacher", "old_student", "new_student", "new_oracle")


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


def load_models(args, lane):
    teachers, students = [], []
    for teacher_path, run in ((OLD_TEACHER, OLD_RUN), (NEW_TEACHER, NEW_RUN)):
        teacher, identity, _ = load_teacher(CONTROLLER, teacher_path, lane, args.device)
        saved = torch.load(run / "train/best.pt", map_location="cpu", weights_only=True)
        assert saved["identity"] == identity
        student = LatentStudent(teacher).to(args.device)
        student.load_state_dict(saved["student"])
        assert all(
            torch.equal(v, teacher.decoder.state_dict()[k])
            for k, v in student.decoder.state_dict().items()
        )
        teachers.append(teacher)
        students.append(student.eval())
    return teachers, students


def physical(args):
    original = assets(CONTROLLER)
    catalog = balanced_layouts(CLEAN, "validation", 4, args.seed)
    ids = [541, 11, 741, 82, 588, 789, 352, 514]
    cases = [next(r for r in catalog if r["episode_id"] == i) for i in ids]
    # Add one actual latest-Teacher RSI snapshot per phase on shared training layouts.
    pool = torch.load(NEW_RUN / "pool/pool.pt", map_location="cpu", weights_only=True, mmap=True)
    old_paths = {
        str(Path(r["path"]).resolve())
        for r in balanced_layouts(LOGS / "student_bc.VE5O70DU/demos", "train", None, args.seed)
    }
    training = {
        str(Path(r["path"]).resolve()): r for r in balanced_layouts(CLEAN, "train", None, args.seed)
    }
    found = {}
    for bucket in pool["starts"]["online_pool"].values():
        for phase, _, (chunk, row) in bucket:
            if phase in found:
                continue
            shard = pool["starts"]["online_shards"][chunk]
            path = pool["references"][int(shard["reference"][row])][0]
            if path in old_paths:
                found[phase] = (
                    training[path],
                    {k: v[row : row + 1].clone() for k, v in shard.items()},
                )
    all_cases = cases + [
        r for r, _ in found.values() if r["path"] not in {c["path"] for c in cases}
    ]
    # Catalog paths must be unique.
    all_cases = list({r["path"]: r for r in all_cases}.values())
    n = len(cases)
    lane = open_lane(args, original, all_cases, args.output / "scene.xml", n * len(MODES))
    try:
        teachers, students = load_models(args, lane)
        history = ObservationHistory(lane.count)
        reward = ReferenceTrackingReward(lane)
        monitor = PhysicsMonitor(lane)
        term = SevereTracking(lane)
        refs = torch.arange(n).repeat(len(MODES))
        lane.reset(lane.rows, reference=refs, frame=torch.zeros_like(refs), jitter=False)
        history.reset(lane.rows)
        alive = torch.ones(lane.count, dtype=torch.bool)
        lengths = torch.zeros(lane.count, dtype=torch.long)
        ends = torch.zeros_like(lengths)
        records, samples, branches = [], [], []
        snapshots = deque(maxlen=8)
        branch_seeds = {}
        with torch.no_grad():
            for t in range(11100):
                if t % 10 == 0:
                    snapshots.append(
                        (t, physical_snapshot(lane, history, reward, torch.arange(3 * n, 4 * n)))
                    )
                state, clip, frame, gate, inputs = packed_inputs(lane, history, args.device)
                z0, m0 = query_teacher(teachers[0], lane.bank, inputs, clip, frame, gate)
                z1, m1 = query_teacher(teachers[1], lane.bank, inputs, clip, frame, gate)
                sz0, sm0, _ = students[0](*inputs[:3])
                sz1, sm1, _ = students[1](*inputs[:3])
                sm0, sm1 = sm0.cpu(), sm1.cpu()
                motion = torch.cat(
                    [m0[:n], m1[n : 2 * n], sm0[2 * n : 3 * n], sm1[3 * n : 4 * n], sm1[4 * n :]]
                )
                motion[4 * n :, -1] = m1[4 * n :, -1]
                bank = lane.bank
                ref = bank.at(clip, frame)
                phase = phases(bank, clip, frame, gate)
                over_xy = (
                    (state[:, BALL][:, :2] - bank.basket[:2]).abs() + bank.radius <= bank.half
                ).all(-1)
                over_rim = (
                    over_xy
                    & (state[:, BALL][:, 2] - bank.radius > bank.rim)
                    & gate[:, PLACE].bool()
                )
                target = bank.target(clip, gate)
                anchor = lane.eq_data[lane.rows, lane.hold_ids[target], :3].clone()
                row = dict(
                    state=state.numpy(),
                    reference=ref.numpy(),
                    frame=frame.numpy(),
                    gate=gate.numpy(),
                    phase=phase.numpy(),
                    qpos=lane.qpos.clone().numpy(),
                    motion=motion.numpy(),
                    old_teacher=m0.numpy(),
                    new_teacher=m1.numpy(),
                    old_latent=z0.numpy(),
                    new_latent=z1.numpy(),
                    old_student_latent=sz0.cpu().numpy(),
                    new_student_latent=sz1.cpu().numpy(),
                    old_student=sm0.numpy(),
                    new_student=sm1.numpy(),
                    legal_release=over_rim.numpy(),
                    basket_margin=(
                        bank.half - (state[:, BALL][:, :2] - bank.basket[:2]).abs() - bank.radius
                    ).numpy(),
                    rim_margin=(state[:, BALL][:, 2] - bank.radius - bank.rim).numpy(),
                    anchor=anchor.numpy(),
                    release_frame=bank.events[clip, gate[:, TASK], RELEASE].numpy(),
                    orientation_error=rotation_error_squared(state[:, 3:7], ref[:, 3:7])
                    .sqrt()
                    .numpy(),
                )
                if t % 10 == 0:
                    keep = alive & healthy(lane, state)
                    samples.append(
                        {
                            k: v[keep].cpu()
                            for k, v in zip(("history", "task", "command", "future"), inputs)
                        }
                        | {
                            "phase": phase[keep],
                            "origin": (lane.rows // n)[keep],
                            "episode": torch.tensor(ids).repeat(len(MODES))[keep],
                            "frame": frame[keep],
                            "target": gate[keep, TASK],
                            "state": state[keep],
                            "old_z": z0[keep],
                            "new_z": z1[keep],
                            "old_motion": m0[keep],
                            "new_motion": m1[keep],
                        }
                    )
                before = monitor.before()
                following, rf, done, switch, events, _ = lane.step(
                    motion_to_motor23(motion, bank.execution_spec)
                )
                warning, reset = monitor.after(before)
                valid = healthy(lane, following) & ~warning & ~reset
                severe = term.observe(lane, state, following, clip, rf, gate, done, switch, valid)
                severe[: 2 * n] = False
                ending = done | severe | ~valid
                reasons = lane.end_reason.clone()
                reasons[severe] = 10
                reasons[~valid] = 11
                row.update(
                    events=torch.stack(events, -1).numpy(),
                    assist=lane.assist_step.clone().numpy(),
                    following=following.numpy(),
                    next_gate=lane.gate.clone().numpy(),
                    reason=reasons.numpy(),
                    actual_jaw=state[:, Q][:, -2:].mean(-1).numpy(),
                )
                for i in range(n):
                    index = 3 * n + i
                    if alive[index] and ending[index] and not events[-1][index]:
                        # 20–30 preceding control steps, before the terminal event.
                        position = min(snapshots, key=lambda item: abs(item[0] - max(0, t - 25)))
                        branch_seeds[i] = (
                            position[0],
                            t,
                            int(reasons[index]),
                            {k: v[i : i + 1].clone() for k, v in position[1].items()},
                        )
                records.append(row)
                lengths += alive.long()
                ends[alive & ending] = reasons[alive & ending]
                alive &= ~ending
                if not alive.any():
                    break
            outcomes = []
            for i, length in enumerate(lengths.tolist()):
                ep = {k: np.stack([r[k][i] for r in records[:length]]) for k in records[0]}
                file = args.output / f"{MODES[i // n]}_{ids[i % n]}.npz"
                np.savez_compressed(file, **ep)
                outcomes.append(
                    dict(
                        mode=MODES[i // n],
                        episode=ids[i % n],
                        steps=length,
                        reason=END_REASONS[int(ends[i])],
                        placements=int(ep["events"][:, 3].sum()),
                        success=bool(ep["events"][:, 4].any()),
                    )
                )
            write(args.output / "physical.json", outcomes)
            del records
            # Paired interventions begin from the exact archived pre-step state.
            for i, (step, failed, reason, snap) in branch_seeds.items():
                expanded = {k: v.expand(lane.count, *v.shape[1:]).clone() for k, v in snap.items()}
                for label in ("student", "oracle_jaw", "teacher_motion", "teacher"):
                    restore(lane, lane.rows, expanded, history=history)
                    lane.controls.copy_(expanded["controls"])
                    lane.io.write_control(lane.controls)
                    term.reset(lane.rows)
                    start_frame = int(lane.frame[0])
                    placed = drop = release = False
                    trajectory = []
                    for t in range(150):
                        state, clip, frame, gate, inputs = packed_inputs(lane, history, args.device)
                        _, tm = query_teacher(teachers[1], lane.bank, inputs, clip, frame, gate)
                        _, sm, _ = students[1](*inputs[:3])
                        sm = sm.cpu()
                        motion = (
                            tm.clone() if label in ("teacher", "teacher_motion") else sm.clone()
                        )
                        if label == "teacher_motion":
                            motion[:, -1] = sm[:, -1]
                        if label == "oracle_jaw":
                            motion[:, -1] = tm[:, -1]
                        following, rf, done, switch, events, _ = lane.step(
                            motion_to_motor23(motion, lane.bank.execution_spec)
                        )
                        valid = healthy(lane, following)
                        severe = term.observe(
                            lane, state, following, clip, rf, gate, done, switch, valid
                        )
                        placed |= bool(events[3][0])
                        drop |= bool(lane.assist_step[0, 3])
                        release |= bool(lane.assist_step[0, 2])
                        trajectory.append(
                            [
                                state[0, TCP].tolist(),
                                state[0, BALL].tolist(),
                                float(sm[0, -1]),
                                float(tm[0, -1]),
                                float(motion[0, -1]),
                                int(frame[0]),
                                gate[0].tolist(),
                            ]
                        )
                        if done[0] or severe[0] or not valid[0]:
                            break
                    branches.append(
                        dict(
                            episode=ids[i],
                            start_step=step,
                            original_fail_step=failed,
                            original_reason=END_REASONS[reason],
                            branch=label,
                            steps=t + 1,
                            placed=placed,
                            drop=drop,
                            release=release,
                            active=bool(lane.gate[0, ASSIST_ACTIVE]),
                            frame_advance=int(lane.frame[0]) - start_frame,
                            reason="severe_tracking"
                            if severe[0]
                            else END_REASONS[int(lane.end_reason[0])],
                            trace=trajectory,
                        )
                    )
            write(args.output / "branches.json", branches)
            for phase, (case, snap) in found.items():
                snap["reference"].fill_(
                    next(i for i, r in enumerate(all_cases) if r["path"] == case["path"])
                )
                restore(
                    lane,
                    lane.rows,
                    {k: v.expand(lane.count, *v.shape[1:]).clone() for k, v in snap.items()},
                    history=history,
                )
                state, clip, frame, gate, inputs = packed_inputs(lane, history, args.device)
                z0, m0 = query_teacher(teachers[0], lane.bank, inputs, clip, frame, gate)
                z1, m1 = query_teacher(teachers[1], lane.bank, inputs, clip, frame, gate)
                samples.append(
                    {
                        k: v[:1].cpu()
                        for k, v in zip(("history", "task", "command", "future"), inputs)
                    }
                    | {
                        "phase": phases(lane.bank, clip, frame, gate)[:1],
                        "origin": torch.tensor([5]),
                        "episode": torch.tensor([case["episode_id"]]),
                        "frame": frame[:1],
                        "target": gate[:1, TASK],
                        "state": state[:1],
                        "old_z": z0[:1],
                        "new_z": z1[:1],
                        "old_motion": m0[:1],
                        "new_motion": m1[:1],
                    }
                )
        fixed = {k: torch.cat([r[k] for r in samples]) for k in samples[0]}
        # Bound fixed set while balancing provenance and stages.
        generator = torch.Generator().manual_seed(args.seed)
        chosen = []
        for key in torch.stack((fixed["origin"], fixed["phase"]), -1).unique(dim=0):
            idx = ((fixed["origin"] == key[0]) & (fixed["phase"] == key[1])).nonzero(as_tuple=True)[
                0
            ]
            chosen.append(idx[torch.randperm(len(idx), generator=generator)[:512]])
        indices = torch.cat(chosen)
        fixed = {k: v[indices] for k, v in fixed.items()}
        torch.save(fixed, args.output / "fixed.pt")
        analyze_fixed(args, teachers, students, fixed)
    finally:
        lane.close()


def analyze_fixed(args, teachers, students, data):
    rows = []
    for phase, name in enumerate(PHASES):
        indices = (data["phase"] == phase).nonzero(as_tuple=True)[0]
        if not len(indices):
            continue
        b = {k: v[indices].to(args.device) for k, v in data.items()}
        inputs = (b["history"], b["task"], b["command"])
        with torch.no_grad():
            old_z, new_z = b["old_z"], b["new_z"]
            old_student_z, old_motion, _ = students[0](*inputs)
            new_student_z, new_motion, _ = students[1](*inputs)
            motions = {
                "old_teacher": b["old_motion"],
                "new_teacher": b["new_motion"],
                "old_z_new_decoder": teachers[1].decoder(*inputs, old_z),
                "new_z_old_decoder": teachers[0].decoder(*inputs, new_z),
                "old_student": old_motion,
                "old_student_new_decoder": teachers[1].decoder(*inputs, old_student_z),
                "new_student": new_motion,
            }
            old_centered = old_z - old_z.mean(0)
            new_centered = new_z - new_z.mean(0)
            corr = (old_centered * new_centered).sum(0) / (
                old_centered.square().sum(0) * new_centered.square().sum(0)
            ).sqrt().clamp_min(1e-12)
            row = dict(
                phase=name,
                count=len(indices),
                latent_rmse=float((old_z - new_z).square().mean().sqrt()),
                latent_correlation=corr.tolist(),
                old_mean=old_z.mean(0).tolist(),
                new_mean=new_z.mean(0).tolist(),
                old_std=old_z.std(0, unbiased=False).tolist(),
                new_std=new_z.std(0, unbiased=False).tolist(),
                old_range=(old_z.amax(0) - old_z.amin(0)).tolist(),
                new_range=(new_z.amax(0) - new_z.amin(0)).tolist(),
                motion_rmse={
                    label: {
                        g: float(
                            (m[:, list(ch)] - b["new_motion"][:, list(ch)]).square().mean().sqrt()
                        )
                        for g, ch in ACTION_GROUPS.items()
                        if g != "jaw"
                    }
                    for label, m in motions.items()
                },
            )
        row["gradients"] = {}
        for label, student in zip(("old", "new"), students, strict=True):
            mini = {k: b[k][:512] for k in ("history", "task", "command")}
            mini["teacher_latent"] = b[label + "_z"][:512]
            mini["teacher_motion"] = b[label + "_motion"][:512]
            _, terms = imitation_loss(student, mini)
            gradients = [
                torch.cat(
                    [
                        v.flatten()
                        for v in torch.autograd.grad(
                            terms[k] * weight,
                            tuple(student.encoder.parameters()),
                            retain_graph=True,
                        )
                    ]
                )
                for k, weight in (("action", 1), ("latent", 0.1), ("jaw", 1))
            ]
            g = torch.stack(gradients)
            normalized = torch.nn.functional.normalize(g, dim=1)
            row["gradients"][label] = {
                "norms": g.norm(dim=1).tolist(),
                "cosines": (normalized @ normalized.T).tolist(),
                "total_action_cosine": float(
                    torch.nn.functional.cosine_similarity(g.sum(0), g[0], dim=0)
                ),
            }
        rows.append(row)
    write(args.output / "fixed_audit.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--cpus", type=int, nargs="+", default=list(range(0, 20, 2)))
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    physical(args)
