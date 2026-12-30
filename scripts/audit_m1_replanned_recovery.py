#!/usr/bin/env python3
"""Paired physical evaluation of state-conditioned local M1 references."""

import argparse
import gzip
import json
from collections import Counter
from contextlib import closing
from pathlib import Path

import torch
from audit_m1_distillation_physics import load_arm, panel
from m1_student_local_physics import rollout

from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger import load_teacher
from supermimic.sugarv2.student_dagger_train import open_lane

AUDIT = Path("docs/results/m1_teacher_student_distillation_audit/raw.json.gz")


def capture(args, original, catalogue, teacher):
    with gzip.open(args.audit, "rt") as stream:
        audit = json.load(stream)
    cases, plan, _ = panel(args, catalogue)
    recovery = torch.load(args.historical.with_name("student.pt"), map_location="cpu",
                          weights_only=True)["recovery"]
    selected = []
    for label, path in (("30499", args.historical), ("33662", args.final)):
        model = load_arm(args, teacher, args.identity, label, path.with_name("student.pt"))
        branches = audit["recoverability"][f"recoverability_{label}"]["branches"]
        severe = [r for r in branches if r["class"] == "severe"
                  and r["teacher_remainder"]["window_frames"] >= 100]
        controls = [next(r for r in branches
                         if r["class"] == kind and r["teacher_remainder"]["window_frames"] >= 100)
                    for kind in ("student_near", "action_deviation")]
        traces, captures = rollout(args, original, catalogue, cases, plan, teacher, model, recovery,
                              args.output / f"capture_{label}.xml", detail=True,
                              audit_capture=tuple(sorted({r["tick"] for r in severe + controls})))
        positions = {case["id"]: i for i, case in enumerate(cases)}
        for r in severe + controls:
            i = positions[r["source_case"]]
            state = captures[i][r["tick"]].copy()
            selected.append({"policy": label, "snapshot": state, "case": cases[i]["id"], "tick": r["tick"],
                             "class": r["class"], "training_layout": catalogue[cases[i]["clip"]]["episode_id"],
                             "original_audit": r["teacher_remainder"],
                             "contacts": traces[i][1]["wheel_contact"][r["tick"]:r["tick"]+1].clone()})
    # Keep the exact archived denominator even if two captures were equivalent.
    torch.save(selected, args.output / "snapshots.pt")
    write_json(args.output / "capture.json", {"states": len(selected),
               "cohorts": dict(Counter(x["class"] for x in selected))})


def evaluate_students(args, original, catalogue, teacher):
    from supermimic.sugarv2.adaptive_expert_recovery import LocalReference, execute_recovery

    packs = [torch.load(path, map_location="cpu", weights_only=True, mmap=True) for path in args.branch]
    jobs = [{"snapshot": p["snapshot"]} for p in packs]
    clip_ids = [int(p["snapshot"]["reference"][0]) for p in packs]
    chosen = sorted(set(clip_ids))
    clips = [chosen.index(c) for c in clip_ids]
    refs = [LocalReference(**{k: p[k] for k in (
        "frames", "events", "lift_caps", "turn_ends", "scene", "join", "prefix")}, timing={}) for p in packs]
    results = {}
    with closing(open_lane(args, original, [catalogue[c] for c in chosen],
                           args.output / "student.xml", len(packs))) as lane:
        for policy in args.student:
            name, path = policy.split("=", 1)
            model = load_arm(args, teacher, args.identity, name, Path(path))
            old, _ = execute_recovery(args, lane, teacher, [dict(j) for j in jobs], clips, [None]*len(jobs),
                                      student=model)
            new, _ = execute_recovery(args, lane, teacher, [dict(j) for j in jobs], clips, refs, student=model)
            results[name] = [{"asset": str(asset.resolve()), "layout_id": catalogue[clip]["episode_id"],
                              "original_command": a, "replanned_command": b}
                             for asset, clip, a, b in zip(args.branch, clip_ids, old, new, strict=True)]
    write_json(args.output / "student_recovery.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("capture", "compare", "student"))
    for flag in ("controller", "clean", "teacher", "historical", "best", "final", "diagnosis", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--cpus", type=int, nargs="+", default=[0, 2, 4, 6])
    parser.add_argument("--horizon", type=int, default=1500)
    parser.add_argument("--branch", type=Path, action="append", default=[])
    parser.add_argument("--student", action="append", default=[], metavar="NAME=FILE")
    args = parser.parse_args()
    if args.stage == "student" and not (args.branch and args.student):
        parser.error("Student recovery requires archived branch references and student checkpoints")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=args.stage == "compare")
    if args.stage == "compare" and any((args.output / name).exists() for name in
                                       ("paired_recovery.json", "gate.json", "verified_replanned.pt")):
        parser.error("Copy snapshots.pt to a fresh output directory before comparing")
    catalogue = balanced_layouts(args.clean, "train", 32, args.seed)
    validation = balanced_layouts(args.clean, "validation", None, args.seed)
    assert not {r["episode_id"] for r in catalogue} & {r["episode_id"] for r in validation}
    original = assets(args.controller)
    scenes = args.output / f"assets_{args.stage}.xml"
    # Initialize identity with the original geometry, irrespective of replanning.
    with closing(open_lane(args, original, catalogue[:1], scenes, 1)) as lane:
        teacher, args.identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
    if args.stage == "capture":
        capture(args, original, catalogue, teacher)
    elif args.stage == "student":
        evaluate_students(args, original, catalogue, teacher)
    else:
        from supermimic.sugarv2.adaptive_expert_recovery import compare
        compare(args, original, catalogue, teacher)


if __name__ == "__main__":
    main()
