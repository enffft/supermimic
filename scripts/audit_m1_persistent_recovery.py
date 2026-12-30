#!/usr/bin/env python3
"""Audit the actual optimizer batches, physical evaluations and recovery checkpoint handoff."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import torch
from audit_m1_student_dynamic_rsi_anchor import verify_anchor, verify_inventory

from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_recovery_replay import RECOVERY_REPLAY_CONTRACT

EXPOSURE = ("total_supervised_draws", "teacher_draws", "student_draws", "first_swing_draws",
            "optimization_updates_with_case")


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(lhs, rhs, path="state"):
    if isinstance(lhs, torch.Tensor):
        torch.testing.assert_close(lhs, rhs, rtol=0, atol=0, msg=path)
    elif isinstance(lhs, dict):
        require(lhs.keys() == rhs.keys(), f"Checkpoint dictionary mismatch at {path}")
        for key in lhs:
            compare(lhs[key], rhs[key], f"{path}.{key}")
    elif isinstance(lhs, (list, tuple)):
        for i, (left, right) in enumerate(zip(lhs, rhs, strict=True)):
            compare(left, right, f"{path}.{i}")
    else:
        require(lhs == rhs, f"Checkpoint value mismatch at {path}")


def evaluations(directory):
    summaries = []
    for path in sorted(directory.glob("development_*/results.json")):
        results = read(path)
        checkpoint = directory / f"checkpoint_{results['iteration']:08d}"
        case_report = read(checkpoint / "persistent_recovery.json")
        metrics = results["persistent_recovery"]
        cohorts = defaultdict(list)
        for i in case_report["panel"]:
            case_id = str(i)
            cohorts[case_report["cases"][case_id]["cohort"]].append(metrics["cases"][case_id])
            cohorts["all"].append(metrics["cases"][case_id])
        aggregate = {}
        for name, cases in cohorts.items():
            complete = [m["yaw_rate_rmse_complete"] for m in cases
                        if m["yaw_rate_rmse_complete"] is not None]
            aggregate[name] = {
                "passed": sum(m["completed"] and m["first_swing_success"] for m in cases),
                "first_swing": sum(m["first_swing_success"] for m in cases),
                "alternations_mean": sum(m["alternations"] for m in cases) / len(cases),
                "complete_yaw_count": len(complete),
                "complete_yaw_rmse_mean": sum(complete) / len(complete) if complete else None,
            }
        rows = results["scenes"]
        require(len(rows) == 20, "Fixed validation must contain 20 full tasks")
        placements = [sum(any(b["task"] == i and b["placed"] for b in r["per_target"])
                          for r in rows) for i in range(4)]
        summaries.append({
            "checkpoint": str(checkpoint.resolve()), "iteration": results["iteration"],
            "elapsed_s": results["elapsed_s"], "score": results["score"],
            "panel": aggregate, "case_metrics": metrics["cases"], "controls": metrics["controls"],
            "cases": case_report, "boundary": metrics["boundary"],
            "anchor": results["fixed_anchor_probe"], "full_tasks": {
                "first_capture": sum(any(b["task"] == 0 and b["assisted_capture"]
                                         for b in r["per_target"]) for r in rows),
                "placements_by_ball": placements, "placements": sum(placements),
                "success": sum(r["success"] for r in rows), "scenes": rows,
            },
        })
    return summaries


def audit(directory, expected_seconds):
    initial = next(iter(sorted(directory.glob("checkpoint_*"))))
    latest = (directory / "latest").resolve()
    first, last = [read(path / "persistent_recovery.json") for path in (initial, latest)]
    batches, totals = 0, Counter()
    exposures = defaultdict(Counter)
    throughput, memory, cuda = [], [], []
    with (directory / "training.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            totals.update({key: row[key] for key in (
                "valid_transitions", "invalid_transitions", "numerical_failures", "normal_task_failures")})
            throughput.append(row["valid_samples_s"])
            memory.append(row["peak_rss_mib"])
            cuda.append(row["peak_cuda_mib"])
            for loss in row["losses"]:
                sampling = loss["sampling"]
                require(sampling["gait_pool_counts"] == RECOVERY_REPLAY_CONTRACT["batch_mix"],
                        "Training did not use the exact six-source quota")
                require(sampling["anchor_sample_count"] == 128, "Fixed Anchor quota differs")
                draws = sampling["persistent_case_draws"]
                require(sum(x["teacher"] + x["student"] for x in draws.values()) == 256,
                        "Missing case supervision in optimizer update")
                batches += 1
                for serial, draw in draws.items():
                    exposures[serial].update(dict(zip(
                        EXPOSURE, (draw["teacher"] + draw["student"], draw["teacher"], draw["student"],
                                   draw["first_swing"], 1), strict=True)))
    require(not totals["invalid_transitions"] and not totals["numerical_failures"],
            "Training recorded invalid physical transitions")
    require(batches > 0, "No optimization updates")
    for serial in map(str, first["panel"]):
        require(all(exposures[serial][key] > 0 for key in EXPOSURE), f"Missing exposure for case {serial}")
    for serial, item in last["cases"].items():
        for key in EXPOSURE:
            require(item[key] - first["cases"].get(serial, {}).get(key, 0) == exposures[serial][key],
                    f"Checkpoint and actual optimizer exposures disagree on {serial}/{key}")
    delta = {}
    starts_first, starts_last = [read(path / "student_rsi.json") for path in (initial, latest)]
    for name, count in starts_last["starts"].items():
        delta[name] = count - starts_first["starts"][name]
    matches = [end - start for end, start in zip(starts_last["first_label_matches"],
                                                starts_first["first_label_matches"], strict=True)]
    first_state, last_state = [torch.load(path / "state.pt", map_location="cpu", mmap=True, weights_only=True)
                               for path in (initial, latest)]
    def awaiting_labels(state):
        rsi = state["student_rsi"]
        pending = (rsi["origin"] >= 0) & (rsi["window"]["age"] == 0)
        return [int((pending & (state["starts"]["source"] == mode)).sum()) for mode in (2, 3)]
    pending_first, pending_last = map(awaiting_labels, (first_state, last_state))
    require(matches == [delta[name] + before - after for name, before, after in
                         zip(("student_visited", "student_failure"), pending_first, pending_last, strict=True)]
            and min(matches) > 0,
            "Dynamic initialization is missing or did not verify Teacher first labels")
    repeats = [end - start for end, start in zip(starts_last["repeat_draws"],
                                                starts_first["repeat_draws"], strict=True)]
    require(repeats[1] > 0, "Failure RSI did not repeat any practice states")
    seconds = last_state["elapsed_s"] - first_state["elapsed_s"]
    require(seconds >= expected_seconds, "Training stopped before its requested effective budget")
    require(last_state["anchor_reference"] == first_state["anchor_reference"],
            "Fixed Anchor reference changed")
    layout_audit = read(directory / "student_rsi_resume.json")
    inventory = verify_inventory(last_state, layout_audit["training_layout_ids"],
                                 layout_audit["validation_layout_ids"])
    stages = last_state["persistent_recovery"]
    for serial, item in stages["cases"].items():
        case = item["case"]
        require(layout_audit["training_layout_ids"][case["clip"]] not in layout_audit["validation_layout_ids"]
                and serial == item["failure_rsi_id"], "Invalid persistent case ID or training layout")
    boundaries = evaluations(directory)
    branch = [json.loads(row) for row in (directory / "teacher_gait_recovery.jsonl").read_text().splitlines()]
    rsi_evictions = {job["eviction"]["id"]: job["eviction"] for row in branch
                     for job in row["cases"] if job.get("eviction") is not None}
    return {
        "initial": str(initial.resolve()), "final": str(latest.resolve()), "seconds": seconds,
        "batches": batches, "transitions": totals, "exposures": exposures, "starts": delta,
        "matched_labels": matches, "repeat_draws": repeats, "anchor": last_state["anchor_reference"],
        "inventory": inventory, "import_reference": stages["import_reference"],
        "case_rsi_evictions": {i: rsi_evictions[int(i)] for i in last["cases"]
                               if int(i) in rsi_evictions},
        "valid_samples_s_median": median(throughput), "peak_rss_mib": max(memory), "cuda_mib": max(cuda),
        "teacher_checked": sum(row["collected"] for row in branch),
        "teacher_accepted": sum(row["accepted"] for row in branch),
        "online_case_collection": [row["persistent_case"] for row in branch if "persistent_case" in row],
        "evaluations": boundaries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", required=True, type=Path)
    parser.add_argument("--formal", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    smoke = audit(args.smoke, 240)
    manifest = read(Path(smoke["anchor"]["manifest"]))
    summary = {"smoke": smoke, "original_anchor": verify_anchor(
        smoke["anchor"], Path(manifest["source_checkpoint"]), manifest["references"])}
    if args.formal:
        formal = audit(args.formal, 1800)
        before, after = [torch.load(Path(item) / "state.pt", map_location="cpu", mmap=True,
                                    weights_only=True) for item in (smoke["final"], formal["initial"])]
        for key in ("persistent_recovery", "student_rsi", "gait_recovery", "physical", "optimizer",
                    "student", "replay", "rng", "anchor_reference", "expert_rng", "collector", "contract"):
            previous, resumed = before[key], after[key]
            if key == "persistent_recovery":
                # Beginning-of-stage evaluation refreshes this informational field only.
                for state in (previous, resumed):
                    for item in state["cases"].values():
                        item.pop("last_evaluation")
            compare(previous, resumed, key)
        require(sum(row["boundary"] for row in formal["evaluations"]) == 3,
                "Expected three distinct 10-minute mastery boundaries")
        summary["formal"] = formal
    write_json(args.output, summary)


if __name__ == "__main__":
    main()
