#!/usr/bin/env python3
"""Controlled local M1 Student fit and physical rollout with or without latent supervision."""

import argparse
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from m1_student_local_physics import diagnostic_candidates, rollout, verify_student_rows

from supermimic.sugarv2.command_latent_data import assets, digest
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger import LatentStudent, load_teacher, warm_start_student
from supermimic.sugarv2.student_dagger_train import open_lane, paths_contract

LABELS = ("history", "task", "command", "teacher_latent", "teacher_motion")
PROVENANCE = ("reference_clip", "reference_frame", "ball_index", "phase")
DATA_FIELDS = (
    LABELS
    + PROVENANCE
    + (
        "robot_state",
        "wheel_contact",
        "wheel_clearance",
        "planned_contact",
        "tracking",
        "executed_motion",
        "qpos",
        "qvel",
    )
)


def load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def student_at(args, teacher, identity, state_path):
    saved = load(state_path)
    exported = state_path.with_name("student.pt")
    policy = LatentStudent(teacher).to(args.device)
    warm_start_student(policy, exported, identity)
    for group, params in policy.learned_state().items():
        for key, value in params.items():
            torch.testing.assert_close(value.cpu(), saved["student"][group][key], rtol=0, atol=0)
    policy.gripper.requires_grad_(False)
    return policy.eval(), load(exported)["recovery"]


def descriptor(case):
    return {
        key: value
        for key, value in case.items()
        if key not in ("snapshot", "first_z", "first_motion", "first_command")
    }


def shortlist(candidates):
    selected = {}
    for carry in (False, True):
        for sign in (-1, 1):
            group = [c for c in candidates if c["carry"] == carry and c["direction"] == sign]
            hard = sorted(group, key=lambda c: (-c["failures"], -c["results"], c["id"]))
            onset = [c for c in hard if c["entry"]]
            stable = sorted(group, key=lambda c: (-(c["results"] - c["failures"]), c["id"]))
            for c in hard[:16] + onset[:10] + stable[:8]:
                selected[c["id"]] = c
    return list(selected.values())


def select_cases(candidates, screening, *, limit=6, usable=None):
    difficulty = [
        case
        for case in candidates
        if screening[case["id"]]["teacher"]["completed"]
        and screening[case["id"]]["teacher"]["first_swing_success"]
        and not screening[case["id"]]["historical"]["completed"]
        and (usable is None or case["id"] in usable)
    ]
    controls = [
        case
        for case in candidates
        if screening[case["id"]]["teacher"]["completed"]
        and screening[case["id"]]["historical"]["completed"]
    ]
    hard = []
    used = set()
    features = set()
    for _ in range(limit):
        options = [c for c in difficulty if c["clip"] not in used]
        if not options:
            break

        def rank(c):
            tags = {
                (0, c["carry"], c["direction"]),
                (1, not c["carry"] and c["target"] > 0),
                (2, c["entry"]),
                (3, c["target"]),
            }
            return len(tags - features), c["failures"], c["results"], -c["id"]

        picked = max(options, key=rank)
        hard.append(picked)
        used.add(picked["clip"])
        features.update(
            {
                (0, picked["carry"], picked["direction"]),
                (1, not picked["carry"] and picked["target"] > 0),
                (2, picked["entry"]),
                (3, picked["target"]),
            }
        )
    good = []
    for sign in (-1, 1):
        available = [c for c in controls if c["clip"] not in used]
        if not available:
            break
        picked = max(
            available,
            key=lambda c: (
                c["direction"] == sign,
                screening[c["id"]]["historical"]["first_swing_success"],
                screening[c["id"]]["historical"]["alternations"],
                -c["id"],
            ),
        )
        good.append(picked)
        used.add(picked["clip"])
    if len(hard) < 4 or len(good) != 2:
        raise RuntimeError(
            f"Physical screening produced {len(hard)} difficult and {len(good)} control layouts"
        )
    return hard, good


def save_trace(path, trace):
    np.savez_compressed(path, **{key: value.numpy() for key, value in trace.items()})


def cache_rows(case, trace, ids, source, verified=None):
    frames = trace["reference_frame"][ids]
    first = (case["swing_first"] - 4 <= frames) & (frames <= case["swing_last"])
    count = len(ids)

    def codes(value):
        return torch.full((count,), value, dtype=torch.long)

    return {key: trace[key][ids] for key in DATA_FIELDS} | {
        "snapshot_id": codes(case["id"]),
        "trajectory_id": codes(2 * case["id"] + source),
        "step": ids,
        "source": codes(source),
        "first_swing": first,
        "teacher_recoverable": torch.ones(count, dtype=torch.bool)
        if verified is None
        else verified[ids],
    }


def collect(args, original, catalogue, source, teacher, historical, recovery):
    folder = args.output / "collection"
    folder.mkdir()
    candidates, plan = diagnostic_candidates(source["student_rsi"]["entries"][1], catalogue)
    selected = shortlist(candidates)
    print(
        f"Screening {len(selected)} physical states from {len(candidates)} eligible snapshots",
        flush=True,
    )
    screen = {}
    for start in range(0, len(selected), 48):
        jobs = selected[start : start + 48]
        t, _ = rollout(
            args,
            original,
            catalogue,
            jobs,
            plan,
            teacher,
            None,
            recovery,
            folder / f"screen_teacher_{start:03d}.xml",
        )
        s, _ = rollout(
            args,
            original,
            catalogue,
            jobs,
            plan,
            teacher,
            historical,
            recovery,
            folder / f"screen_historical_{start:03d}.xml",
        )
        for case, (tm, _), (sm, _) in zip(jobs, t, s, strict=True):
            screen[case["id"]] = {"snapshot": descriptor(case), "teacher": tm, "historical": sm}
        print(f"Screened {len(screen)}/{len(selected)}", flush=True)
    write_json(
        folder / "screening.json", {"eligible": len(candidates), "tested": list(screen.values())}
    )
    provisional, _ = select_cases(selected, screen, limit=14)
    teacher_runs, _ = rollout(
        args,
        original,
        catalogue,
        provisional,
        plan,
        teacher,
        None,
        recovery,
        folder / "teacher.xml",
        detail=True,
    )
    student_runs, captures = rollout(
        args,
        original,
        catalogue,
        provisional,
        plan,
        teacher,
        historical,
        recovery,
        folder / "historical.xml",
        detail=True,
        capture_student=True,
    )
    probes = [
        (i, t, snap, trace)
        for i, ((_, trace), saved) in enumerate(zip(student_runs, captures, strict=True))
        for t, snap in saved.items()
        if trace["valid"][t]
    ]
    passing = verify_student_rows(
        args,
        original,
        catalogue,
        provisional,
        plan,
        teacher,
        recovery,
        probes,
        folder / "takeover_verification.xml",
    )
    print(
        f"Teacher physically verified {len(passing)}/{len(probes)} safe Student frames", flush=True
    )
    passed = Counter(i for i, _ in passing)
    practical = {
        case["id"]: {
            "student_verified_frames": passed[i],
            "teacher_complete": teacher_runs[i][0]["completed"],
            "historical_complete": student_runs[i][0]["completed"],
        }
        for i, case in enumerate(provisional)
    }
    write_json(folder / "collection_screening.json", practical)
    usable = {
        key
        for key, counts in practical.items()
        if counts["student_verified_frames"] >= 12
        and counts["teacher_complete"]
        and not counts["historical_complete"]
    }
    hard, controls = select_cases(selected, screen, usable=usable)
    print(
        f"Selected difficult {[c['id'] for c in hard]}; controls {[c['id'] for c in controls]}",
        flush=True,
    )
    offsets = {case["id"]: i for i, case in enumerate(provisional)}
    data, details = [], []
    for case in hard:
        case_id = case["id"]
        i = offsets[case_id]
        tm, teacher_trace = teacher_runs[i]
        sm, student_trace = student_runs[i]
        student_verified = torch.tensor(
            [(i, t) in passing for t in range(len(student_trace["valid"]))]
        )
        teacher_ids = teacher_trace["valid"].nonzero().flatten()
        student_ids = student_verified.nonzero().flatten()
        t = cache_rows(case, teacher_trace, teacher_ids, 0)
        s = cache_rows(case, student_trace, student_ids, 1, student_verified)
        if not t["first_swing"].any():
            raise RuntimeError(f"Missing first-swing supervision for snapshot {case_id}")
        data.extend((t, s))
        for label, trace in (("teacher", teacher_trace), ("historical", student_trace)):
            save_trace(folder / f"{case_id}_{label}.npz", trace)
        details.append(
            descriptor(case)
            | {
                "teacher": tm,
                "historical": sm,
                "teacher_rows": len(teacher_ids),
                "student_rows": len(student_ids),
                "student_safe_probes": sum(j == i for j, *_ in probes),
                "teacher_first_swing": int(t["first_swing"].sum()),
                "student_first_swing": int(s["first_swing"].sum()),
                "first_verified_student_step": int(student_ids[0]),
                "last_verified_student_step": int(student_ids[-1]),
            }
        )
    payload = {key: torch.cat([item[key] for item in data]) for key in data[0]}
    assert payload["history"].shape[1:] == (10, 78)
    assert payload["task"].shape[1:] == (4,) and payload["command"].shape[1:] == (6,)
    assert torch.stack([value.isfinite().all() for value in payload.values()]).all()
    assert len(torch.stack((payload["trajectory_id"], payload["step"]), -1).unique(dim=0)) == len(
        payload["step"]
    )
    assert set(payload["reference_clip"].unique().tolist()) == {case["clip"] for case in hard}
    assert not {c["clip"] for c in controls} & set(payload["reference_clip"].unique().tolist())
    dataset = args.output / "dataset.pt"
    torch.save(payload, dataset)
    torch.save(
        {"difficult": hard, "controls": controls, "reference_plan": plan}, args.output / "cases.pt"
    )
    manifest = {
        "dataset_sha256": digest(dataset),
        "cases_sha256": digest(args.output / "cases.pt"),
        "rows": len(payload["source"]),
        "trajectories": len(payload["trajectory_id"].unique()),
        "teacher_rows": int((payload["source"] == 0).sum()),
        "student_rows": int((payload["source"] == 1).sum()),
        "first_swing_rows": int(payload["first_swing"].sum()),
        "difficult": details,
        "controls": [screen[c["id"]] for c in controls],
        "training_layout_ids": [row["episode_id"] for row in catalogue],
        "failure_checkpoint": str(args.final.resolve()),
        "historical_checkpoint": str(args.historical.resolve()),
    }
    write_json(args.output / "dataset_manifest.json", manifest)
    print(
        f"Cached {manifest['rows']} rows in {manifest['trajectories']} physical trajectories",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "train", "evaluate", "all"))
    for name in ("controller", "clean", "teacher", "historical", "final", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpus", type=int, nargs="+", default=[0, 2, 4, 6])
    parser.add_argument("--seed", type=int, default=731)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    source = load(args.final)
    assert source["iteration"] == 51162 and load(args.historical)["iteration"] == 30499
    catalogue = balanced_layouts(args.clean, "train", 32, args.seed)
    validation_ids = {
        r["episode_id"] for r in balanced_layouts(args.clean, "validation", None, args.seed)
    }
    assert all(r["split"] == "train" for r in catalogue)
    assert not {r["episode_id"] for r in catalogue} & (validation_ids | {730481, 730578, 730744})
    args.output.mkdir(parents=True, exist_ok=args.stage in ("train", "evaluate"))
    scene = args.output / f"model_{args.stage}.xml"
    original = assets(args.controller)
    with closing(open_lane(args, original, catalogue, scene, 1)) as lane:
        refs = paths_contract(lane.bank)
        assert (
            source["contract"]["references"]
            == refs
            == load(args.historical)["contract"]["references"]
        )
        teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
        assert source["contract"]["identity"] == identity
        historical, recovery = student_at(args, teacher, identity, args.historical)
        if args.stage in ("collect", "all"):
            collect(args, original, catalogue, source, teacher, historical, recovery)
        if args.stage in ("train", "evaluate", "all"):
            from m1_student_local_fit import evaluate, fit

            if args.stage in ("train", "all"):
                fit(args, historical, identity, recovery)
            if args.stage in ("evaluate", "all"):
                evaluate(
                    args, original, catalogue, teacher, historical, identity, recovery, lane.bank
                )


if __name__ == "__main__":
    main()
