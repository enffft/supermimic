#!/usr/bin/env python3
"""Compare frozen Teacher latents and deployable Student controllers on shared inputs."""
import argparse
from pathlib import Path

import torch

from supermimic.sugarv2.command_latent import ObservationHistory, ACTION_GROUPS
from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts, physical_evaluate
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger import LatentStudent, load_teacher, warm_start_student
from supermimic.sugarv2.student_dagger_train import open_lane, packed_inputs, query_teacher, healthy
from supermimic.sugarv2.tracking_validity import PhysicsMonitor


@torch.no_grad()
def main(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    original = assets(args.controller)
    cases = balanced_layouts(args.clean, "validation", 1, args.seed)
    lane = open_lane(args, original, cases, args.output / "scene.xml", len(cases))
    try:
        old_teacher, old_identity, _ = load_teacher(args.controller, args.old_teacher, lane, args.device)
        teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
        old = LatentStudent(old_teacher).to(args.device).eval()
        warm_start_student(old, args.student, old_identity)
        migrated = LatentStudent(teacher).to(args.device).eval()
        migration = warm_start_student(migrated, args.student, identity)
        history = ObservationHistory(lane.count)
        monitor = PhysicsMonitor(lane)
        refs = torch.arange(lane.count)
        lane.reset(lane.rows, reference=refs, frame=torch.zeros_like(refs), jitter=False)
        alive = torch.ones(lane.count, dtype=torch.bool)
        sums = {}
        size = 0
        for _ in range(args.steps):
            state, clip, frame, gate, inputs = packed_inputs(lane, history, args.device)
            old_z, old_motion = query_teacher(old_teacher, lane.bank, inputs, clip, frame, gate)
            z, motion = query_teacher(teacher, lane.bank, inputs, clip, frame, gate)
            student_z, old_student_motion, _ = old(*inputs[:3])
            migrated_z, migrated_motion, _ = migrated(*inputs[:3])
            torch.testing.assert_close(student_z, migrated_z, rtol=0, atol=0)
            torch.testing.assert_close(old_student_motion[:, -1], migrated_motion[:, -1], rtol=0, atol=0)
            old_z_new_decoder = teacher.decoder(*inputs[:3], old_z.to(args.device)).cpu()
            new_z_old_decoder = old_teacher.decoder(*inputs[:3], z.to(args.device)).cpu()
            before = monitor.before()
            following, _, done, _, _, _ = lane.step(motion_to_motor23(motion, lane.bank.execution_spec))
            warning, reset = monitor.after(before)
            valid = alive & healthy(lane, following) & ~warning & ~reset
            pairs = {
                "teacher_latent": (old_z, z),
                "student_latent": (student_z.cpu(), z),
            }
            for name, (a, b) in pairs.items():
                sums[name] = sums.get(name, 0.) + float((a[valid]-b[valid]).square().mean(-1).sum())
            for label, a, b in (
                ("teacher_motion", old_motion, motion),
                ("old_z_new_decoder", old_z_new_decoder, motion),
                ("new_z_old_decoder", new_z_old_decoder, motion),
                ("student_before", old_student_motion.cpu(), motion),
                ("student_migrated", migrated_motion.cpu(), motion),
            ):
                for group, indices in ACTION_GROUPS.items():
                    key = label + "_" + group
                    sums[key] = sums.get(key, 0.) + float((a[valid][:, list(indices)]-b[valid][:, list(indices)]).square().mean(-1).sum())
            size += int(valid.sum())
            alive &= valid & ~done
            if not alive.any(): break
        result = {"migration": migration, "samples": size,
                  "fixed_input_rmse": {k: (v/size)**.5 for k,v in sums.items()}}
    finally:
        lane.close()
    for name, net in (("original", old), ("migrated", migrated)):
        folder = args.output / name
        folder.mkdir()
        rows = physical_evaluate(original, net, None, cases, args.cpus, folder, 11100,
                                 reference_gripper=True, student_policy=True)
        result[name] = {"scenes": rows, "success": sum(r["success"] for r in rows),
                        "placements": sum(r["placements"] for r in rows)}
    write_json(args.output / "results.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("controller", "clean", "teacher", "old_teacher", "student", "output"):
        parser.add_argument("--" + name.replace("_","-"), type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--cpus", type=int, nargs="+", default=list(range(0,20,2)))
    parser.add_argument("--steps", type=int, default=1200)
    main(parser.parse_args())
