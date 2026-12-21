#!/usr/bin/env python3
"""Read-only replay and paired physical grasp audit for the M1 DAgger run."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from supermimic.kinematics.rotations import quat_apply_inverse
from supermimic.sugarv2.ball_teacher import ASSIST_OPENING_M, BALL, BALL_VEL, TCP, Q
from supermimic.sugarv2.command_latent import ACTION_GROUPS, ObservationHistory
from supermimic.sugarv2.command_latent_data import assets, digest
from supermimic.sugarv2.command_latent_rollout import balanced_layouts, restore
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_reference import (
    ASSIST_ACTIVE,
    PLACE,
    PLACED,
    RECOVER,
    REF_TCP,
    RELEASE,
    RELEASED,
    TASK,
    TCP_VEL,
    TOOL,
    WAIT,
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


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


def models(args, lane):
    teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
    result = {}
    for name in ("best", "final"):
        saved = torch.load(args.run / "train" / f"{name}.pt", map_location="cpu", weights_only=True)
        assert saved["identity"] == identity
        net = LatentStudent(teacher).to(args.device)
        net.load_state_dict(saved["student"])
        assert all(
            torch.equal(v, teacher.decoder.state_dict()[k])
            for k, v in net.decoder.state_dict().items()
        )
        result[name] = net.eval()
    return teacher, result


def losses(student, batch):
    z, motion, _ = student(batch["history"], batch["task"], batch["command"])
    width = student.decoder.action_upper - student.decoder.action_lower
    err = ((motion - batch["teacher_motion"]) / width).square()
    return torch.stack(
        [
            sum(err[:, list(ACTION_GROUPS[k])].mean(-1) for k in ("leg", "wheel", "arm")) / 3,
            (z - batch["teacher_latent"]).square().mean(-1),
            err[:, -1],
        ],
        -1,
    )


def replay_audit(args):
    original = assets(args.controller)
    catalog = balanced_layouts(args.clean, "train", None, args.seed)
    lane = open_lane(args, original, catalog, args.output / "replay_scene.xml", 1)
    try:
        teacher, nets = models(args, lane)
        bank = lane.bank
        output = {
            "checkpoint_hashes": {name: digest(args.run / "train" / f"{name}.pt") for name in nets}
        }
        history_log = [json.loads(line) for line in (args.run / "train/training.jsonl").open()]
        for name, folder, end in (
            ("best", "checkpoint_00005220", 5220),
            ("final", "checkpoint_00005351", 5351),
        ):
            saved = torch.load(
                args.run / "train" / folder / "state.pt",
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
            assert saved["iteration"] == end
            assert all(
                str(p.resolve()) == ref[0]
                for p, ref in zip(bank.paths, saved["contract"]["references"], strict=True)
            )
            data = saved["replay"]["data"]
            n = len(data["frame"])
            clock = saved["replay"]["clock"]
            order = torch.arange(clock - n, clock) % n
            clip, frame = data["clip"], data["frame"]
            # Task switch advances from recover to recover+1. The historical
            # ring retains place mode but lacks actual released/assist gate.
            marks = bank.events[clip]
            slots = torch.arange(marks.shape[1])[None, :]
            task = (
                (frame[:, None] > marks[:, :, RECOVER]) & (slots < bank.ball_count[clip, None] - 1)
            ).sum(-1)
            gate = torch.zeros((n, lane.gate.shape[1]), dtype=torch.long)
            gate[:, TASK], gate[:, PLACE] = task, data["task"][:, -1].long()
            gate[:, RELEASED] = (
                (data["teacher_motion"][:, -1] >= ASSIST_OPENING_M)
                & gate[:, PLACE].bool()
                & (frame >= marks[torch.arange(n), task, RELEASE])
            )
            stage = phases(bank, clip, frame, gate)
            recent = order[-8192:]
            counts = stage.bincount(minlength=8).float()
            fresh = stage[recent].bincount(minlength=8).float()
            # Expected draw frequency at this saved ring, not archived SGD indices.
            sample_prob = 0.5 * counts / n + 0.5 * fresh / len(recent)
            # The stored jaw must agree with the current or next reference
            # frame (basket waiting holds the command frame).
            jaw_now = bank.at(clip, frame)[:, 35:37].mean(-1)
            next_frame = bank.command_frame(clip, frame, gate)
            jaw_next = bank.at(clip, next_frame)[:, 35:37].mean(-1)
            jaw_error = torch.minimum(
                (data["teacher_motion"][:, -1] - jaw_now).abs(),
                (data["teacher_motion"][:, -1] - jaw_next).abs(),
            )
            per = []
            deltas = []
            channel_deltas = []
            max_teacher_error = 0.0
            with torch.no_grad():
                for indices in torch.arange(n).split(4096):
                    b = {
                        k: data[k][indices].to(args.device)
                        for k in ("history", "task", "command", "teacher_motion", "teacher_latent")
                    }
                    per.append(torch.stack([losses(net, b) for net in nets.values()]).cpu())
                    zz, mm, _ = nets["best"](b["history"], b["task"], b["command"])
                    zz2, mm2, _ = nets["final"](b["history"], b["task"], b["command"])
                    deltas.append(
                        torch.stack(
                            (
                                (zz - zz2).square().mean(-1).sqrt(),
                                (mm[:, :22] - mm2[:, :22]).square().mean(-1).sqrt(),
                                (mm[:, -1] - mm2[:, -1]).abs(),
                            ),
                            -1,
                        ).cpu()
                    )
                    channel_deltas.append((mm - mm2).square().cpu())
                    pred = teacher.decoder(
                        b["history"], b["task"], b["command"], b["teacher_latent"]
                    )
                    max_teacher_error = max(
                        max_teacher_error,
                        float((pred[:, :22] - b["teacher_motion"][:, :22]).abs().max()),
                    )
            per = torch.cat(per, 1)
            deltas = torch.cat(deltas)
            channel_deltas = torch.cat(channel_deltas)
            a, b = order[:-1024], order[1024:]
            same = (data["history"][a, 1:] == data["history"][b, :-1]).flatten(1).all(-1)
            prev = (data["history"][b, -1, 51:74] - data["executed_motor"][a]).abs().amax(-1)
            rows = []
            cumulative = torch.tensor(
                [
                    sum(c["phase_visits"][i] for r in history_log[:end] for c in r["collection"])
                    for i in range(8)
                ]
            )
            for i, phase in enumerate(PHASES):
                mask = stage == i
                rows.append(
                    dict(
                        phase=phase,
                        collected=int(cumulative[i]),
                        ring=int(counts[i]),
                        recent=int(fresh[i]),
                        expected_sample_fraction=float(sample_prob[i]),
                        loss_best=per[0, mask].mean(0).tolist() if mask.any() else None,
                        loss_final=per[1, mask].mean(0).tolist() if mask.any() else None,
                        output_drift=deltas[mask].mean(0).tolist() if mask.any() else None,
                        channel_rms_drift=channel_deltas[mask].mean(0).sqrt().tolist()
                        if mask.any()
                        else None,
                    )
                )
            jaw = data["teacher_motion"][:, -1]
            switch = (jaw[a] >= 0.03) != (jaw[b] >= 0.03)
            transition = same & switch
            params = saved["optimizer"]["param_groups"][0]
            steps = [float(x["step"]) for x in saved["optimizer"]["state"].values()]
            output[name] = dict(
                iteration=end,
                clock=clock,
                contract=saved["contract"]["training"],
                parameter_steps=steps,
                lr=params["lr"],
                phases=rows,
                jaw_label_max_error=float(jaw_error.max()),
                jaw_label_mismatch_count=int((jaw_error > 1e-6).sum()),
                optimizer_moment_norms={
                    k: float(
                        torch.stack(
                            [v[k].norm() for v in saved["optimizer"]["state"].values()]
                        ).norm()
                    )
                    for k in ("exp_avg", "exp_avg_sq")
                },
                severe_count=sum(
                    c["termination"]["severe_tracking"]
                    for r in history_log[:end]
                    for c in r["collection"]
                ),
                previous_action_pairs=int(same.sum()),
                previous_action_max_error=float(prev[same].max()),
                max_teacher_decoder_label_error=max_teacher_error,
                jaw_closed_fraction=float((jaw < 0.03).float().mean()),
                jaw_transition_fraction=float(transition.sum() / same.sum()),
                jaw_transition_count=int(transition.sum()),
                task_counts=task.bincount(minlength=4).tolist(),
                start_counts=saved["starts"]["start_counts"].tolist(),
                loss_columns=["action", "latent", "jaw"],
                drift_columns=["latent_rms", "motion_mixed_si_rms", "jaw_abs_m"],
            )
            difficulty = saved["starts"]["distribution"]
            # Sum effective difficult-start mass by phase tags actually stored
            # in the Teacher seed pool and online RSI slots.
            pool_file = torch.load(
                args.run / "pool/pool.pt", map_location="cpu", weights_only=True, mmap=True
            )
            buckets = {k: list(v) for k, v in pool_file["starts"]["online_pool"].items()}
            for k, v in saved["starts"]["online_pool"].items():
                buckets.setdefault(k, []).extend(v)
            for label in ("uniform", "difficult"):
                mass = torch.zeros(8, dtype=torch.float64)
                for keys, prob in difficulty.values():
                    for k, w in zip(keys.tolist(), prob.tolist(), strict=True):
                        bucket = buckets[k]
                        weight = (
                            (w if label == "difficult" else 1 / len(keys))
                            / len(difficulty)
                            / len(bucket)
                        )
                        for phase, _, _ in bucket:
                            mass[phase] += weight
                output[name][label + "_rsi_phase_probability"] = mass.tolist()
            # Pure diagnostic gradients on a fixed subset of manipulation labels.
            idx = torch.where((stage == 2) | (stage == 3))[0][:2048]
            batch = {
                k: data[k][idx].to(args.device)
                for k in ("history", "task", "command", "teacher_motion", "teacher_latent")
            }
            net = nets[name]
            _, terms = imitation_loss(net, batch)
            gradients = []
            for k in ("action", "latent", "jaw"):
                g = torch.autograd.grad(
                    terms[k], tuple(net.encoder.parameters()), retain_graph=True
                )
                gradients.append(torch.cat([v.flatten() for v in g]))
            output[name]["encoder_gradient_norms"] = [float(g.norm()) for g in gradients]
            output[name]["encoder_gradient_cosines"] = (
                torch.nn.functional.normalize(torch.stack(gradients), dim=-1)
                @ torch.nn.functional.normalize(torch.stack(gradients), dim=-1).T
            ).tolist()
            del saved, data, per
        output["parameter_change"] = {}
        for name in ("encoder", "gripper"):
            aa = torch.cat([v.detach().flatten() for v in getattr(nets["best"], name).parameters()])
            bb = torch.cat(
                [v.detach().flatten() for v in getattr(nets["final"], name).parameters()]
            )
            output["parameter_change"][name] = {
                "relative_l2": float((aa - bb).norm() / aa.norm()),
                "max_abs": float((aa - bb).abs().max()),
            }
        for start, end, label in ((5089, 5220, "before_best"), (5220, 5351, "after_best")):
            rows = history_log[start:end]
            arr = {
                key: np.array([l[key] for r in rows for l in r["losses"]])
                for key in ("action", "latent", "jaw", "grad")
            }
            output[label] = {
                k: {
                    "mean": float(v.mean()),
                    "p95": float(np.quantile(v, 0.95)),
                    "max": float(v.max()),
                }
                for k, v in arr.items()
            }
            output[label]["clip_count"] = int((arr["grad"] > 1).sum())
        write(args.output / "replay.json", output)
    finally:
        lane.close()


@torch.no_grad()
def physical_audit(args):
    original = assets(args.controller)
    catalog = balanced_layouts(args.clean, "validation", 1, args.seed)
    modes = (
        "teacher",
        "best",
        "best_oracle",
        "final",
        "final_oracle",
        "best_encoder_final_jaw",
        "final_encoder_best_jaw",
    )
    count = len(catalog)
    lane = open_lane(args, original, catalog, args.output / "scene.xml", count * len(modes))
    try:
        teacher, nets = models(args, lane)
        hybrids = {}
        for name, enc, jaw in ((modes[5], "best", "final"), (modes[6], "final", "best")):
            hybrids[name] = deepcopy(nets[enc])
            hybrids[name].gripper.load_state_dict(nets[jaw].gripper.state_dict())
        nets.update(hybrids)
        history = ObservationHistory(lane.count)
        reward = ReferenceTrackingReward(lane)
        monitor = PhysicsMonitor(lane)
        termination = SevereTracking(lane)
        refs = torch.arange(count).repeat(len(modes))
        lane.reset(lane.rows, reference=refs, frame=torch.zeros_like(refs), jitter=False)
        history.reset(lane.rows)
        alive = torch.ones(lane.count, dtype=torch.bool)
        lengths = torch.zeros_like(lane.rows)
        end_reason = torch.zeros_like(lane.rows)
        records = []
        failure_snapshots = {}
        saved_wait = set()
        for step in range(11100):
            state, clip, frame, gate, inputs = packed_inputs(lane, history, args.device)
            tz, tm = query_teacher(teacher, lane.bank, inputs, clip, frame, gate)
            motion = tm.clone()
            pred_jaw = tm[:, -1].clone()
            for i, name in enumerate(modes[1:], 1):
                sl = slice(i * count, (i + 1) * count)
                _, m, _ = nets[name.replace("_oracle", "")](*(v[sl] for v in inputs[:3]))
                pred_jaw[sl] = m[:, -1].cpu()
                motion[sl] = m.cpu()
                if name.endswith("_oracle"):
                    motion[sl, -1] = tm[sl, -1]
            bank = lane.bank
            ref = bank.at(clip, frame)
            rel = state[:, BALL] - state[:, TCP]
            local = quat_apply_inverse(state[:, TOOL], rel)
            actual = state[:, Q][:, -2:].mean(-1)
            distance = rel.norm(dim=-1)
            half = actual.maximum(motion[:, -1])
            radial = distance <= 0.045
            gap = local[:, 0].abs() <= half
            closed = motion[:, -1] < ASSIST_OPENING_M
            eligible = ~gate[:, PLACE].bool() & ~gate[:, RELEASED].bool() & ~gate[:, PLACED].bool()
            capture = radial & gap & closed & eligible & ~gate[:, ASSIST_ACTIVE].bool()
            # Snapshot history before current observation is pushed on a branch.
            # Store at the next pre-step boundary below, after physics.
            row = dict(
                state=state.cpu().numpy(),
                reference=ref.cpu().numpy(),
                frame=frame.numpy(),
                gate=gate.numpy(),
                command_frame=bank.command_frame(clip, frame, gate).numpy(),
                phase=phases(bank, clip, frame, gate).numpy(),
                local=local.numpy(),
                distance=distance.numpy(),
                actual_jaw=actual.numpy(),
                teacher_jaw=tm[:, -1].numpy(),
                student_jaw=pred_jaw.numpy(),
                executed_jaw=motion[:, -1].numpy(),
                relative_speed=(state[:, BALL_VEL] - state[:, TCP_VEL]).norm(dim=-1).numpy(),
                orientation_error=rotation_error_squared(
                    state[:, TOOL], ref[:, REF_TCP.start + 3 : REF_TCP.stop]
                )
                .sqrt()
                .numpy(),
                radial=radial.numpy(),
                gap=gap.numpy(),
                closed=closed.numpy(),
                eligible=eligible.numpy(),
                capture_predict=capture.numpy(),
                qpos=lane.qpos.clone().numpy(),
                motion=motion.numpy(),
            )
            previous = monitor.before()
            motor = motion_to_motor23(motion, bank.execution_spec)
            following, reward_frame, done, switch, events, _ = lane.step(motor)
            warning, reset = monitor.after(previous)
            valid = healthy(lane, following) & ~warning & ~reset
            severe = termination.observe(
                lane, state, following, clip, reward_frame, gate, done, switch, valid
            )
            severe[:count] = False
            ending = done | severe | ~valid
            reasons = lane.end_reason.clone()
            reasons[severe] = 10
            reasons[~valid] = 11
            row.update(
                events=torch.stack(events, -1).numpy(),
                assist=lane.assist_step.clone().numpy(),
                next_gate=lane.gate.clone().numpy(),
                following=following.numpy(),
                reason=reasons.numpy(),
                valid=valid.numpy(),
            )
            records.append(row)
            lengths += alive.long()
            end_reason[alive & ending] = reasons[alive & ending]
            for i in range(count, 5 * count):
                key = (i, int(gate[i, TASK]))
                if (
                    alive[i]
                    and lane.gate[i, WAIT] >= 5
                    and not lane.gate[i, PLACE]
                    and key not in saved_wait
                ):
                    saved_wait.add(key)
                    failure_snapshots[key] = physical_snapshot(
                        lane, history, reward, torch.tensor([i])
                    )
            alive &= ~ending
            if not alive.any():
                break
        summaries = []
        for i, length in enumerate(lengths.tolist()):
            name = modes[i // count]
            case = catalog[i % count]
            ep = {k: np.stack([r[k][i] for r in records[:length]]) for k in records[0]}
            path = args.output / f"{name}_{case['episode_id']}.npz"
            np.savez_compressed(path, **ep)
            captures = ep["assist"][:, 0]
            assert np.array_equal(captures, ep["capture_predict"])
            attempts = []
            for target in np.unique(ep["gate"][:, TASK]):
                mask = (
                    (ep["gate"][:, TASK] == target)
                    & ep["eligible"]
                    & ~ep["gate"][:, ASSIST_ACTIVE].astype(bool)
                )
                if not mask.any():
                    continue
                radial, gap, closed = ep["radial"], ep["gap"], ep["closed"]
                closest = np.where(mask)[0][np.argmin(ep["distance"][mask])]
                attempts.append(
                    dict(
                        target=int(target),
                        capture=bool(captures[mask].any()),
                        min_distance_m=float(ep["distance"][closest]),
                        closest_frame=int(ep["frame"][closest]),
                        jaw_at_closest_m=float(ep["executed_jaw"][closest]),
                        actual_jaw_at_closest_m=float(ep["actual_jaw"][closest]),
                        local_x_at_closest_m=float(ep["local"][closest, 0]),
                        radial_steps=int((mask & radial).sum()),
                        radial_gap_steps=int((mask & radial & gap).sum()),
                        radial_closed_steps=int((mask & radial & closed).sum()),
                        eligible_overlap_steps=int((mask & radial & gap & closed).sum()),
                        first_lift=bool(ep["events"][ep["gate"][:, TASK] == target, 1].any()),
                    )
                )
            summaries.append(
                dict(
                    mode=name,
                    episode_id=case["episode_id"],
                    steps=length,
                    reason=END_REASONS[int(end_reason[i])],
                    success=bool(ep["events"][:, 4].any()),
                    placements=int(ep["events"][:, 3].sum()),
                    attempts=attempts,
                )
            )
        write(args.output / "physical.json", summaries)
        # Branch each actual wait snapshot for a second using the same history,
        # pairing autonomous motion/jaw, oracle jaw and expert takeover.
        branches = []
        for (i, target), snap in failure_snapshots.items():
            name = modes[i // count]
            if name not in ("best", "final"):
                continue
            for branch in ("student", "oracle_jaw", "teacher"):
                restore(
                    lane,
                    lane.rows,
                    {k: v.expand(lane.count, *v.shape[1:]).clone() for k, v in snap.items()},
                    history=history,
                )
                lane.controls.copy_(snap["controls"].expand_as(lane.controls))
                lane.io.write_control(lane.controls)
                cap = lift = False
                start_frame = int(lane.frame[0])
                for t in range(50):
                    state, clip, frame, gate, inputs = packed_inputs(lane, history, args.device)
                    _, tm = query_teacher(teacher, lane.bank, inputs, clip, frame, gate)
                    motion = tm
                    if branch != "teacher":
                        _, m, _ = nets[name](*inputs[:3])
                        motion = m.cpu()
                        if branch == "oracle_jaw":
                            motion[:, -1] = tm[:, -1]
                    following, _, done, _, events, _ = lane.step(
                        motion_to_motor23(motion, lane.bank.execution_spec)
                    )
                    cap |= bool(lane.assist_step[0, 0])
                    lift |= bool(events[1][0])
                    if done[0]:
                        break
                branches.append(
                    dict(
                        mode=name,
                        episode_id=catalog[i % count]["episode_id"],
                        target=target,
                        branch=branch,
                        capture=cap,
                        lift=lift,
                        steps=t + 1,
                        frame_advance=int(lane.frame[0]) - start_frame,
                        distance_m=float((following[0, BALL] - following[0, TCP]).norm()),
                        reason=END_REASONS[int(lane.end_reason[0])],
                    )
                )
        write(args.output / "branches.json", branches)
    finally:
        lane.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("controller", "clean", "teacher", "run", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--mode", choices=("replay", "physical"), required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--cpus", type=int, nargs="+", default=list(range(0, 20, 2)))
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    (replay_audit if args.mode == "replay" else physical_audit)(args)
