#!/usr/bin/env python3
"""Collect immutable CVAE labels on genuine Best8467 physical transitions."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from audit_m1_cvae_student_latent import capture, models, shared_forward, write
from supermimic.kinematics.rotations import heading_yaw
from supermimic.sugarv2.ball_teacher import TCP
from supermimic.sugarv2.command_latent import ObservationHistory, motor_coordinates
from supermimic.sugarv2.command_latent_data import assets, digest
from supermimic.sugarv2.command_latent_rollout import balanced_layouts, restore
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_reference import IMPACT, LIFT, RECOVER, REF_TCP, RELEASE, TASK
from supermimic.sugarv2.student_dagger_train import (
    SevereTracking, healthy, load_pool, open_lane, packed_inputs, paths_contract,
)
from supermimic.sugarv2.tracking_reward import ReferenceTrackingReward
from supermimic.sugarv2.tracking_rsi import PHASES, DifficultStarts, phases
from supermimic.sugarv2.tracking_validity import PhysicsMonitor, finite_rows

SCHEMA = "m1_cvae_fixed_student_corrections_v1"


def rsi_jobs(lane, pool, seed):
    groups = defaultdict(list)
    for bucket in pool.pool.values():
        for stage, _, (shard, index) in bucket:
            data = pool.seed_shards[shard]
            clip = int(data["reference"][index])
            target = int(data["gate"][index, TASK])
            # A retreat start close to the existing switch links both tasks.
            if stage == 7 and int(data["frame"][index]) < int(lane.bank.events[clip, target, RECOVER]) - 55:
                continue
            groups[clip, target, stage].append((shard, index))
    rng = np.random.default_rng(seed)
    jobs = [group[rng.integers(len(group))] for _, group in sorted(groups.items())]
    rng.shuffle(jobs)
    return jobs


def correction_errors(state, ref):
    xy = (state[:, :2] - ref[:, :2]).norm(dim=-1)
    angle = heading_yaw(state[:, 3:7]) - heading_yaw(ref[:, 3:7])
    yaw = torch.atan2(angle.sin(), angle.cos())
    tcp = (state[:, TCP] - ref[:, REF_TCP][:, :3]).norm(dim=-1)
    return torch.stack((xy, yaw, tcp), -1)


def process(args, lane, teacher, student, recovery, split, jobs, path, pool=None):
    history = ObservationHistory(lane.count)
    tracker = SevereTracking(lane, **recovery)
    monitor = PhysicsMonitor(lane)
    bank = lane.bank
    center, scale = motor_coordinates(bank.execution_spec)
    rsi = pool is not None
    source = "rsi" if rsi else "birth"
    limit = args.rsi_steps if rsi else args.steps
    phase_count = torch.zeros((4, len(PHASES)), dtype=torch.long)
    episodes, transitions, invalid, excluded = 0, 0, 0, 0
    snapshots, metadata, saved_cases = [], [], set()
    entries = []
    for start in range(0, len(jobs), lane.count):
        active = jobs[start:start + lane.count]
        count = len(active)
        padded = active + active[-1:] * (lane.count - count)
        lane.reset(lane.rows, reference=torch.zeros_like(lane.rows), frame=torch.zeros_like(lane.rows), jitter=False)
        history.reset(lane.rows)
        tracker.reset(lane.rows)
        if rsi:
            values = [(pool.seed_shards[shard], index) for shard, index in padded]
            batch = {k: torch.stack([data[k][i] for data, i in values]) for k in values[0][0]}
            restore(lane, lane.rows, batch, restart=True, history=history)
            lane.controls.copy_(batch["controls"])
            lane.io.write_control(lane.controls)
        else:
            refs = torch.tensor(padded)
            lane.reset(lane.rows, reference=refs, frame=torch.zeros_like(refs), jitter=False)
        alive = lane.rows < count
        episode_id = start + lane.rows
        samples = []
        for step in range(limit):
            if rsi and step in (24, 48, 72) and len(snapshots) < 6:
                c, f, g = lane.reference, lane.frame, lane.gate
                errors = correction_errors(lane.state(), bank.at(c, f))
                stages = phases(bank, c, f, g)
                eligible = alive & (tracker.age == 0)
                for task_group, lo, hi in ((False, .025, .080), (True, .025, .080),
                                            (False, .080, .155), (True, .080, .155)):
                    key = (task_group, lo)
                    if sum(r["class"] == list(key) for r in metadata) >= (2 if task_group else 1):
                        continue
                    score = torch.maximum(errors[:, 0], errors[:, 2])
                    eligible_group = eligible & ((g[:, TASK] > 0) == task_group) & (score >= lo) & (score < hi)
                    for index in eligible_group.nonzero(as_tuple=True)[0].tolist():
                        clip = int(c[index])
                        if clip in saved_cases:
                            continue
                        saved_cases.add(clip)
                        snapshots.append(capture(lane, history, tracker, monitor, torch.tensor([index])))
                        metadata.append({"snapshot_id": len(snapshots) - 1, "clip": clip, "class": list(key),
                                         "phase": PHASES[int(stages[index])], "task": int(g[index, TASK]) + 1,
                                         "initial_errors": errors[index].tolist(), "rsi_tick": step})
                        break
            state, clip, frame, gate, host = packed_inputs(lane, history, args.device, host=True)
            inputs = tuple(t.to(args.device) for t in host)
            z_s, m_s, z_t, m_t, _ = shared_forward(teacher, student, bank, clip, frame, gate, inputs)
            z_s, m_s, z_t, m_t = (t.cpu() for t in (z_s, m_s, z_t, m_t))
            err = correction_errors(state, bank.at(clip, frame))
            stage = phases(bank, clip, frame, gate)
            target = gate[:, TASK]
            marks = bank.events[clip, target]
            before_valid = healthy(lane, state) & finite_rows(*host, z_s, z_t, m_s, m_t)
            motor = motion_to_motor23(torch.where(before_valid[:, None], m_s, student.decoder.action_center.cpu()),
                                      bank.execution_spec)
            before = monitor.before()
            following, _, done, switch, _, _ = lane.step(motor)
            warning, reset = monitor.after(before)
            motion = center + scale * motor
            expected = torch.cat((motion, motion[:, -1:]), -1)
            executed = torch.isclose(lane.controls[:, lane.motors], expected, rtol=0, atol=3e-6).all(-1)
            valid = before_valid & healthy(lane, following) & ~warning & ~reset & executed
            severe = tracker.observe(lane, state, following, clip, lane.frame, gate, done, switch, valid)
            transitions += int(alive.sum())
            invalid += int((alive & ~valid).sum())
            select = alive & valid & ((step + lane.rows) % args.stride == 0)
            if split == "train":
                clean = (err[:, 0] < .32) & (err[:, 1].abs() < .65) & (err[:, 2] < .26)
                clean &= (tracker.age < 10) & ~severe
                excluded += int((select & ~clean).sum())
                select &= clean
            if select.any():
                h, task, cmd, ref = host
                reference = ref.view(len(ref), 10, 56)
                values = {
                    "history": h, "task": task, "command": cmd, "future": ref,
                    "teacher_latent": z_t, "student_latent": z_s, "teacher_motion": m_t,
                    "student_motion": m_s, "executed_motor": motor, "phase": stage, "target": target,
                    "clip": clip, "frame": frame, "command_frame": bank.command_frame(clip, frame, gate),
                    "source": torch.full_like(clip, int(rsi)), "episode": episode_id, "tick": torch.full_like(clip, step),
                    "tracking": err, "event_offsets": frame[:, None] - marks[:, [IMPACT, LIFT, RELEASE, RECOVER]],
                    "stance": lane.wheel_ground_contacts.clone(),
                    "reference_error": reference[:, 0, 52:56], "switch": switch, "true_frames": lane.elapsed.clone(),
                }
                samples.append({key: val[select] for key, val in values.items()})
                phase_count += (target[select] * len(PHASES) + stage[select]).bincount(
                    minlength=phase_count.numel()).reshape_as(phase_count)
            alive &= ~(done | severe | ~valid)
            if not alive.any():
                break
        if samples:
            tensors = {key: torch.cat([batch[key] for batch in samples]) for key in samples[0]}
            file = f"{split}_{source}_{start:05d}.pt"
            torch.save(tensors, path / file)
            entries.append({"file": file, "rows": len(tensors["phase"]), "sha256": digest(path / file)})
            del tensors
        episodes += count
        print(f"{split} {source} {episodes}/{len(jobs)} episodes, {sum(r['rows'] for r in entries)} rows", flush=True)
    if rsi:
        torch.save(snapshots, path / "recovery_snapshots.pt")
        write(path / "recovery_snapshots.json", metadata)
    return {"shards": entries, "episodes": episodes, "transitions": transitions, "invalid": invalid,
            "excluded_near_terminal": excluded, "target_phase_counts": phase_count.tolist()}


@torch.inference_mode()
def main(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    original = assets(args.controller)
    train = balanced_layouts(args.clean, "train", None, args.seed)
    validation = balanced_layouts(args.clean, "validation", 5, args.seed)
    assert len(train) == 800 and len(validation) == 20
    assert not ({r["layout"] for r in train} & {r["layout"] for r in validation})
    args.output.mkdir(parents=True)
    manifest = {"schema": SCHEMA, "stride": args.stride, "seed": args.seed, "phase_names": PHASES,
                "rsi_steps": args.rsi_steps, "steps": args.steps}
    for split, catalog in (("train", train), ("validation", validation)):
        lane = open_lane(args, original, catalog, args.output / f"{split}.xml", min(args.envs, len(catalog)))
        try:
            teacher, student, identity, recovery, _ = models(args, lane)
            refs = paths_contract(lane.bank)
            manifest.update(identity=identity, student_sha256=digest(args.student), contract=student.contract)
            items = {"references": refs, "layouts": [r["layout"] for r in catalog],
                     "episode_ids": [r["episode_id"] for r in catalog]}
            order = np.random.default_rng(args.seed).permutation(len(catalog)).tolist()
            items["birth"] = process(args, lane, teacher, student, recovery, split, order, args.output)
            if split == "train":
                pool = DifficultStarts(lane, ObservationHistory(lane.count), ReferenceTrackingReward(lane),
                                       (0.3, 0.3, 0.4))
                manifest["rsi_sha256"] = load_pool(args.pool, pool, identity, refs, student.contract)
                jobs = rsi_jobs(lane, pool, args.seed)
                items["rsi"] = process(args, lane, teacher, student, recovery, split, jobs, args.output, pool)
            manifest[split] = items
            write(args.output / "manifest.json", manifest)
        finally:
            lane.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controller", "teacher", "student", "clean", "pool", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--envs", type=int, default=192)
    parser.add_argument("--steps", type=int, default=11100)
    parser.add_argument("--rsi-steps", type=int, default=128)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--cpus", nargs="+", type=int, default=list(range(0, 20, 2)))
    main(parser.parse_args())
