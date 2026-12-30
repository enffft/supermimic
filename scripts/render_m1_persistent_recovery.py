#!/usr/bin/env python3
"""Render two policies from one fixed persistent Recovery Replay snapshot."""

import argparse
from contextlib import closing
from pathlib import Path

import torch
from audit_m1_student_rotation import reference_turns
from diagnose_m1_student_local_learning import load, student_at
from m1_student_local_fit import render_comparison
from m1_student_local_physics import rollout

from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.student_dagger import load_teacher
from supermimic.sugarv2.student_dagger_train import open_lane, paths_contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("controller", "clean", "teacher", "historical", "trained", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--case-id", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--cpus", type=int, nargs="+", default=list(range(0, 20, 2)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True)
    trained_state = load(args.trained)
    store = trained_state["persistent_recovery"]
    if args.case_id not in store["panel"]:
        raise ValueError("Select a case from the fixed training-layout panel")
    case = store["cases"][args.case_id]["case"]
    original = assets(args.controller)
    catalogue = balanced_layouts(args.clean, "train", 32, args.seed)
    with closing(open_lane(args, original, catalogue, args.output / "scene.xml", 1)) as lane:
        if paths_contract(lane.bank) != trained_state["contract"]["references"]:
            raise ValueError("Training reference catalogue changed")
        teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
    plan = torch.nn.utils.rnn.pad_sequence(
        [reference_turns(Path(row["path"]))[1] for row in catalogue], batch_first=True)
    comparison = {}
    scene = args.output / "rollout.xml"
    for name, path in (("30499", args.historical), ("Trained", args.trained)):
        student, recovery = student_at(args, teacher, identity, path)
        [result], _ = rollout(args, original, catalogue, [case], plan, teacher, student, recovery,
                              scene, detail=True)
        comparison[name] = result
    render_comparison(args.output, case, comparison, scene,
                      names=("30499", "Trained"), filename="rotation_comparison.mp4")


if __name__ == "__main__":
    main()
