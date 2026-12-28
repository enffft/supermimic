#!/usr/bin/env python3
"""Evaluate a fitted Prior and sample Teacher recoverability on real snapshots."""

import argparse
import json
from pathlib import Path

import torch

from audit_m1_cvae_student_latent import rollout, write
from summarize_m1_cvae_student_latent import branch_summary, runs
from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts


def snapshots_from(path, stem):
    rows = json.loads((path / (stem + ".json")).read_text())
    states = torch.load(path / (stem + ".pt"), weights_only=True, map_location="cpu")
    return rows, states


@torch.inference_mode()
def main(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    original = assets(args.controller)
    args.output.mkdir(parents=True)
    if args.prior is not None:
        cases = balanced_layouts(args.clean, "validation", 5, args.seed)
        rows, states = snapshots_from(args.audit, "snapshots")
        birth = [{"clip": i, "episode": r["episode_id"], "policy": "student"} for i, r in enumerate(cases)]
        rollout(args, original, cases, args.output / "birth", birth)
        rollout(args, original, cases, args.output / "takeover",
                [r | {"policy": "student"} for r in rows], snapshots=states)
        for name in ("birth", "takeover"):
            write(args.output / f"{name}.json", [branch_summary(r, t) for r, t in runs(args.output / name)])
    else:
        train = balanced_layouts(args.clean, "train", None, args.seed)
        rows, states = snapshots_from(args.data, "recovery_snapshots")
        cases = [train[r["clip"]] for r in rows]
        for i, row in enumerate(rows):
            row.update(clip=i, episode=cases[i]["episode_id"])
            states[i]["reference"].fill_(i)
        branches = [r | {"policy": mode} for r in rows for mode in ("student", "teacher")]
        rollout(args, original, cases, args.output / "coverage", branches, snapshots=states)
        write(args.output / "coverage.json", [branch_summary(r, t) for r, t in runs(args.output / "coverage")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controller", "teacher", "student", "clean", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prior", type=Path)
    mode.add_argument("--data", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=11100)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--cpus", nargs="+", type=int, default=list(range(0, 20, 2)))
    main(parser.parse_args())
