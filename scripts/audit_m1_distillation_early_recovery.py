#!/usr/bin/env python3
"""Compare expert and Student control from early held-ball deviations."""

import argparse
from pathlib import Path

import torch
from audit_m1_distillation_mechanism import CLEAN, CONTROLLER, load_models, write

from supermimic.sugarv2.ball_teacher import TCP
from supermimic.sugarv2.command_latent import ObservationHistory
from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts, restore
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, PLACE, REF_TCP
from supermimic.sugarv2.dynamic_unilab import END_REASONS
from supermimic.sugarv2.student_dagger_train import (
    healthy,
    open_lane,
    packed_inputs,
    physical_snapshot,
    query_teacher,
)
from supermimic.sugarv2.tracking_reward import ReferenceTrackingReward


@torch.no_grad()
def main(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    original = assets(CONTROLLER)
    catalog = balanced_layouts(CLEAN, "validation", 4, args.seed)
    cases = [next(r for r in catalog if r["episode_id"] == i) for i in (741, 82)]
    lane = open_lane(args, original, cases, args.output / "scene.xml", 2)
    try:
        teachers, students = load_models(args, lane)
        history = ObservationHistory(lane.count)
        reward = ReferenceTrackingReward(lane)
        lane.reset(lane.rows, reference=lane.rows, frame=torch.zeros_like(lane.rows), jitter=False)
        snapshots = {}
        for step in range(3000):
            state = lane.state()
            ref = lane.bank.at(lane.reference, lane.frame)
            error = (state[:, TCP] - ref[:, REF_TCP][:, :3]).norm(dim=-1)
            early = (
                lane.gate[:, ASSIST_ACTIVE].bool() & lane.gate[:, PLACE].bool() & (error > 0.075)
            )
            for i in early.nonzero(as_tuple=True)[0].tolist():
                if i not in snapshots:
                    snapshots[i] = (
                        step,
                        physical_snapshot(lane, history, reward, torch.tensor([i])),
                        float(error[i]),
                    )
            if len(snapshots) == len(cases):
                break
            _, _, _, _, inputs = packed_inputs(lane, history, args.device)
            _, motion, _ = students[1](*inputs[:3])
            _, _, done, _, _, _ = lane.step(
                motion_to_motor23(motion.cpu(), lane.bank.execution_spec)
            )
        results = []
        for i, (step, snapshot, error) in snapshots.items():
            full = {k: v.expand(lane.count, *v.shape[1:]).clone() for k, v in snapshot.items()}
            for branch in ("student", "oracle_jaw", "teacher_motion", "teacher"):
                restore(lane, lane.rows, full, history=history)
                lane.controls.copy_(full["controls"])
                lane.io.write_control(lane.controls)
                release = drop = placed = False
                initial_frame = int(lane.frame[0])
                for t in range(400):
                    state, clip, frame, gate, inputs = packed_inputs(lane, history, args.device)
                    _, tm = query_teacher(teachers[1], lane.bank, inputs, clip, frame, gate)
                    _, sm, _ = students[1](*inputs[:3])
                    sm = sm.cpu()
                    motion = tm.clone() if branch in ("teacher", "teacher_motion") else sm.clone()
                    if branch == "teacher_motion":
                        motion[:, -1] = sm[:, -1]
                    if branch == "oracle_jaw":
                        motion[:, -1] = tm[:, -1]
                    following, _, done, _, events, _ = lane.step(
                        motion_to_motor23(motion, lane.bank.execution_spec)
                    )
                    release |= bool(lane.assist_step[0, 2])
                    drop |= bool(lane.assist_step[0, 3])
                    placed |= bool(events[3][0])
                    if done[0] or placed or not healthy(lane, following)[0]:
                        break
                results.append(
                    dict(
                        episode=cases[i]["episode_id"],
                        start_step=step,
                        start_tcp_error=error,
                        branch=branch,
                        steps=t + 1,
                        release=release,
                        drop=drop,
                        placed=placed,
                        frame_advance=int(lane.frame[0]) - initial_frame,
                        reason=END_REASONS[int(lane.end_reason[0])],
                    )
                )
        write(args.output / "results.json", results)
    finally:
        lane.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--cpus", type=int, nargs="+", default=list(range(0, 20, 2)))
    main(p.parse_args())
