#!/usr/bin/env python3
"""Screen M1 Recovery Replay seeds using independent MuJoCo branches."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import torch
from diagnose_m1_student_local_learning import cache_rows, load, shortlist, student_at
from m1_student_local_physics import diagnostic_candidates, rollout, verify_student_rows

from supermimic.sugarv2.command_latent_data import assets, digest
from supermimic.sugarv2.command_latent_rollout import balanced_layouts
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger import load_teacher
from supermimic.sugarv2.student_dagger_train import open_lane, paths_contract
from supermimic.sugarv2.student_rsi import STUDENT_RSI_CONTRACT

DIAGNOSED = (127751, 8599, 576684, 55082)


def passed(metrics):
    return metrics["completed"] and metrics["first_swing_success"]


def screen(args, original, catalogue, cases, plan, teacher, historical, recovery):
    common = (args, original, catalogue, cases, plan, teacher)
    t, _ = rollout(*common, None, recovery, args.output / "screen_teacher.xml")
    s, _ = rollout(*common, historical, recovery, args.output / "screen_student.xml")
    return [(tm, sm) for (tm, _), (sm, _) in zip(t, s, strict=True)]


def collect_rows(args, original, catalogue, cases, plan, teacher, student, recovery, folder, *, max_probes=None):
    common = (args, original, catalogue, cases, plan, teacher)
    t, _ = rollout(*common, None, recovery, folder / "collect_teacher.xml", detail=True)
    s, captures = rollout(*common, student, recovery, folder / "collect_student.xml",
                          detail=True, capture_student=True)
    probes = [(i, step, snap, trace)
              for i, ((_, trace), saved) in enumerate(zip(s, captures, strict=True))
              for step, snap in saved.items() if trace["valid"][step]]
    if max_probes is not None and len(probes) > max_probes:
        indices = torch.linspace(0, len(probes) - 1, max_probes).round().long().tolist()
        probes = [probes[i] for i in indices]
    verified = verify_student_rows(*common, recovery, probes, folder / "verify_student.xml")
    output = []
    for i, (case, (tm, tt), (sm, st)) in enumerate(zip(cases, t, s, strict=True)):
        ids = torch.tensor(sorted(step for index, step in verified if index == i), dtype=torch.long)
        teacher_rows = cache_rows(case, tt, tt["valid"].nonzero().flatten(), 0)
        student_rows = cache_rows(case, st, ids, 1)
        output.append((tm, sm, teacher_rows, student_rows))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("controller", "clean", "teacher", "historical", "failure", "diagnosis", "anchor", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--cpus", type=int, nargs="+", default=list(range(0, 20, 2)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True)
    catalogue = balanced_layouts(args.clean, "train", 32, args.seed)
    validation = balanced_layouts(args.clean, "validation", None, args.seed)
    forbidden = {row["episode_id"] for row in validation} | {730481, 730578, 730744}
    if any(row["split"] != "train" or row["episode_id"] in forbidden for row in catalogue):
        raise ValueError("Recovery assets require a disjoint training catalogue")
    original = assets(args.controller)
    historical_state, failure = load(args.historical), load(args.failure)
    with closing(open_lane(args, original, catalogue, args.output / "scene.xml", 1)) as lane:
        teacher, identity, _ = load_teacher(args.controller, args.teacher, lane, args.device)
        references = paths_contract(lane.bank)
        for state in (historical_state, failure):
            if state["contract"]["references"] != references or state["contract"]["identity"] != identity:
                raise ValueError("Teacher or ordered training references differ")
        historical, recovery = student_at(args, teacher, identity, args.historical)
    if failure["contract"]["student_rsi"] != STUDENT_RSI_CONTRACT:
        raise ValueError("Unsupported Failure RSI asset contract")
    for key in ("pool", "student", "gait_recovery"):
        if historical_state["contract"][key] != failure["contract"][key]:
            raise ValueError(f"Failure RSI {key} differs")

    manifest = json.loads((args.diagnosis / "dataset_manifest.json").read_text())
    for name in ("dataset", "cases"):
        if digest(args.diagnosis / f"{name}.pt") != manifest[f"{name}_sha256"]:
            raise ValueError(f"Diagnosis {name} hash mismatch")
    if Path(manifest["failure_checkpoint"]).resolve() != args.failure.resolve():
        raise ValueError("Diagnosis is from another Failure RSI checkpoint")
    diagnosis, data = (load(args.diagnosis / f"{name}.pt") for name in ("cases", "dataset"))
    entries = failure["student_rsi"]["entries"][1]
    candidates, plan = diagnostic_candidates(entries, catalogue)
    by_id = {case["id"]: case for case in candidates}
    known = [by_id[serial] for serial in DIAGNOSED]
    known_scores = screen(args, original, catalogue, known, plan, teacher, historical, recovery)
    initial = []
    for case, (tm, sm) in zip(known, known_scores, strict=True):
        if not passed(tm) or passed(sm):
            raise ValueError(f"Previously diagnosed case {case['id']} failed paired screening")
        rows = [{key: value[(data["snapshot_id"] == case["id"]) & (data["source"] == source)]
                 for key, value in data.items()} for source in (0, 1)]
        initial.append({"case": case, "cohort": "diagnosed", "teacher": tm, "historical": sm,
                        "rows": rows})

    controls = [{"case": case, "cohort": "unfocused"} for case in diagnosis["difficult"]
                if case["id"] not in DIAGNOSED]
    controls += [{"case": case, "cohort": "normal"} for case in diagnosis["controls"]]
    excluded = {case["clip"] for case in diagnosis["difficult"] + diagnosis["controls"]}
    shortlist_new = shortlist([c for c in candidates if c["clip"] not in excluded])
    eligible = []
    screening = []
    for start in range(0, len(shortlist_new), 32):
        chunk = shortlist_new[start:start + 32]
        for case, (tm, sm) in zip(chunk, screen(args, original, catalogue, chunk, plan,
                                                teacher, historical, recovery), strict=True):
            screening.append({"id": case["id"], "teacher": tm, "historical": sm})
            if passed(tm) and not passed(sm):
                eligible.append(case)
    print(f"New paired-screen successes: {len(eligible)}/{len(screening)}", flush=True)
    used = set()
    bins = set()
    provisional = []
    while eligible:
        case = max(eligible, key=lambda c: (
            (c["carry"], c["direction"]) not in bins,
            c["target"] not in {x["target"] for x in provisional}, c["failures"], c["entry"]))
        provisional.append(case)
        bins.add((case["carry"], case["direction"]))
        used.add(case["clip"])
        eligible = [c for c in eligible if c["clip"] not in used]
    for start in range(0, len(provisional), 10):
        chunk = provisional[start:start + 10]
        collection = collect_rows(args, original, catalogue, chunk, plan, teacher, historical,
                                  recovery, args.output)
        for case, (tm, sm, teachers, students) in zip(chunk, collection, strict=True):
            if passed(tm) and not passed(sm) and len(students["phase"]) >= 12:
                initial.append({"case": case, "cohort": "new", "teacher": tm, "historical": sm,
                                "rows": [teachers, students]})
                if len(initial) == 8:
                    break
        if len(initial) == 8:
            break
    if len(initial) != 8:
        raise ValueError(f"Only {len(initial)} paired cases with verified supervision")

    anchor_reference = {"manifest": str(args.anchor.resolve()), "sha256": digest(args.anchor)}
    if failure["anchor_reference"] != anchor_reference:
        raise ValueError("Anchor does not match the archived Failure RSI experiment")

    path = args.output / "assets.pt"
    payload = {
        "version": 1, "identity": identity, "references": references,
        "pool": failure["contract"]["pool"], "student_rsi_contract": STUDENT_RSI_CONTRACT,
        "historical_sha256": digest(args.historical), "historical_iteration": historical_state["iteration"],
        "failure_sha256": digest(args.failure), "failure_iteration": failure["iteration"],
        "anchor": anchor_reference,
        "initial": initial, "controls": controls, "failure_entries": entries,
    }
    torch.save(payload, path)
    write_json(args.output / "manifest.json", {
        "assets_sha256": digest(path), "failure_entries": len(entries),
        "initial": [{key: item[key] for key in ("cohort", "teacher", "historical")}
                    | {key: item["case"][key] for key in ("id", "episode", "target", "phase", "direction")}
                    | {"rows": [len(rows["history"]) for rows in item["rows"]]} for item in initial],
        "screening": screening, "anchor": payload["anchor"],
        "historical_sha256": payload["historical_sha256"], "failure_sha256": payload["failure_sha256"],
    })
    print(path, flush=True)


if __name__ == "__main__":
    main()
