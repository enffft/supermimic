#!/usr/bin/env python3
"""Check the Student RSI v2 migration, physical smoke, and formal run."""

import argparse
import json
from collections import Counter
from itertools import chain, pairwise
from pathlib import Path

import numpy as np
import torch
from audit_m1_student_dynamic_rsi_anchor import (
    MIX,
    evaluation,
    load,
    read,
    same,
    stream,
    verify_anchor,
    verify_inventory,
)

from supermimic.sugarv2.student_rsi import STUDENT_RSI_CONTRACT, STUDENT_RSI_V1, STUDENT_STARTS


def verify_migration(old, new):
    assert old["contract"]["student_rsi"] == STUDENT_RSI_V1
    assert new["contract"] == old["contract"] | {"student_rsi": STUDENT_RSI_CONTRACT}
    assert new["iteration"] == old["iteration"]
    for key in ("physical", "student", "optimizer", "anchor_reference"):
        same(old[key], new[key], key)
    old_rsi, new_rsi = (s["student_rsi"] for s in (old, new))
    assert new_rsi["_sampling"] == [{}, {}]
    for key in old_rsi.keys() - {"entries", "pending", "_sampling", "recent"}:
        same(old_rsi[key], new_rsi[key], key)
    for key, items in old_rsi["recent"].items():
        same(items, new_rsi["recent"][key], key)
    assert (new_rsi["recent"]["contacts"] == -1).all()
    for old_pool, new_pool in zip(old_rsi["entries"], new_rsi["entries"], strict=True):
        assert old_pool.keys() == new_pool.keys()
        for serial, entry in old_pool.items():
            same(entry, {key: new_pool[serial][key] for key in entry}, f"entry.{serial}")
    assert set(new_rsi["pending"]) == {cell for cell, queue in old_rsi["pending"].items() if queue}
    for cell, queue in new_rsi["pending"].items():
        for old_job, new_job in zip(old_rsi["pending"][cell], queue, strict=True):
            same(old_job, {key: new_job[key] for key in old_job}, f"pending.{cell}")


def verified_batches(directories):
    draws = np.zeros((4, 8), dtype=np.int64)
    batches, transitions, invalid = 0, 0, 0
    throughput, memory, cuda = [], [], []
    for block in chain.from_iterable(
        stream(directory / "training.jsonl") for directory in directories
    ):
        transitions += block["valid_transitions"]
        invalid += block["invalid_transitions"]
        throughput.append(block["valid_samples_s"])
        memory.append(block["rss_mib"])
        cuda.append(block["peak_cuda_mib"])
        for loss in block["losses"]:
            sample = loss["sampling"]
            assert tuple(sample["gait_pool_counts"]) == MIX
            assert sample["anchor_sample_count"] == MIX[-1]
            joint = np.asarray(sample["anchor_by_target_phase"])
            np.testing.assert_array_equal(joint.sum(1), sample["anchor_by_target"])
            assert joint.sum() == MIX[-1]
            assert all(
                np.isfinite(loss[key])
                for key in (
                    "total",
                    "anchor_leg_rmse",
                    "anchor_wheel_rmse",
                    "anchor_arm_rmse",
                    "anchor_latent_mse",
                )
            )
            draws += joint
            batches += 1
    assert batches > 0
    return {
        "batches": batches,
        "valid_transitions": transitions,
        "invalid_transitions": invalid,
        "median_valid_steps_s": float(np.median(throughput)),
        "max_rss_mib": max(memory),
        "peak_cuda_allocated_mib": max(cuda),
        "anchor_by_target_phase": draws.tolist(),
    }


def check_queue(directories, training_count):
    totals = Counter()
    phase_checks = np.zeros((2, 4, 8), dtype=int)
    evictions = []
    logs = (directory / "teacher_gait_recovery.jsonl" for directory in directories)
    for branch in chain.from_iterable(stream(log) for log in logs if log.is_file()):
        before, pending = branch["pending_before"], branch["pending_retained"]
        attempts = branch["collected"]
        assert pending == before - attempts and 0 < attempts <= branch["branch_capacity"] == 8
        assert before <= 32 * STUDENT_RSI_CONTRACT["pending_per_target_phase"]
        totals.update(
            attempts=attempts,
            accepted=branch["accepted"],
            branches=1,
            retained_sum=pending,
            full_branches=int(attempts == 8),
            labels=branch["new_labels"],
        )
        totals["max_pending_before"] = max(totals["max_pending_before"], before)
        for case in branch["cases"]:
            assert 0 <= case["clip"] < training_count
            index = (case["target"], case["phase"])
            phase_checks[(0, *index)] += 1
            phase_checks[(1, *index)] += case["accepted"]
            if case["failure_rsi_id"] is not None:
                assert case["accepted"] and case["admitted_rows"] > 0
            if case["eviction"] is not None:
                evictions.append({"iteration": branch["iteration"], **case["eviction"]})
    assert totals["retained_sum"] > 0
    return dict(totals) | {"by_target_phase": phase_checks.tolist(), "evictions": evictions}


def checkpoint_reports(directories, start, validation, *, technical):
    by_iteration = {}
    for directory in directories:
        for item in evaluation(directory, start, set(validation)):
            prior = by_iteration.setdefault(item["iteration"], item)
            for key in ("score", "scenes", "fixed_anchor_probe"):
                same(prior[key], item[key], key)
    all_evaluations = sorted(by_iteration.values(), key=lambda item: item["iteration"])
    evaluations = [
        item
        for item in all_evaluations
        if technical or abs(item["additional_s"] - 1800 * round(item["additional_s"] / 1800)) < 10
    ]
    resume_evaluations = [item for item in all_evaluations if item not in evaluations]
    previous = None
    for item in evaluations:
        checkpoint = Path(item["checkpoint"])
        if not checkpoint.exists():
            continue
        report = read(checkpoint / "student_rsi.json")
        starts = np.array([report["starts"][source] for source in STUDENT_STARTS])
        outcome = np.array(report["flow_by_pool_target_phase"])
        new = (starts, outcome)
        if previous is not None:
            source_delta = starts - previous[0]
            delta = outcome - previous[1]
            assert np.all(delta >= 0)
            item["stage_rsi"] = {
                "starts": source_delta.tolist(),
                "fraction": (source_delta / max(1, source_delta.sum())).tolist(),
                "flow": delta.tolist(),
            }
        item["rsi_inventory"] = report["inventory_by_pool_target_phase"]
        item["pending_depth"] = report["pending_depth"]
        item["failure_states"] = report["failure_states"]
        previous = new
    return evaluations, resume_evaluations


def audit(directory, source, *, migration=False, technical=False, continuations=()):
    directories = (directory, *continuations)
    last = directories[-1]
    first = load(min(directory.glob("checkpoint_*")) / "state.pt")
    latest = load(last / "latest/state.pt")
    meta = read(directory / "student_rsi_resume.json")
    training, validation = (meta[k + "_layout_ids"] for k in ("training", "validation"))
    if migration:
        assert meta["migrated_v1"]
        verify_migration(source, first)
    else:
        assert not meta["migrated_v1"] and first["contract"] == source["contract"]
        for key in ("physical", "student_rsi", "anchor_reference"):
            same(source[key], first[key], key)
    assert latest["anchor_reference"] == source["anchor_reference"]
    start = source["elapsed_s"]
    assert first["student_rsi_interval_origin"] == latest["student_rsi_interval_origin"] == start
    for previous, continuation in pairwise(directories):
        paused = load(previous / "latest/state.pt")
        resumed = load(min(continuation.glob("checkpoint_*")) / "state.pt")
        for key in (
            "contract",
            "iteration",
            "physical",
            "student",
            "optimizer",
            "student_rsi",
            "anchor_reference",
            "student_rsi_interval_origin",
            "development_contract",
        ):
            same(paused[key], resumed[key], key)
        assert abs(paused["elapsed_s"] - resumed["elapsed_s"]) < 1
        assert resumed["student_rsi_interval_origin"] == start
        continuation_meta = read(continuation / "student_rsi_resume.json")
        for key in ("training_layout_ids", "validation_layout_ids"):
            same(meta[key], continuation_meta[key], key)
    elapsed = latest["elapsed_s"] - start
    planned = 300 if technical else 10800
    assert planned <= elapsed < planned + 10
    inventory = verify_inventory(latest, training, validation)
    assert not inventory["validation_layout_overlap"]
    for pool in latest["student_rsi"]["entries"]:
        for entry in pool.values():
            assert 0 <= entry["failures"] <= entry["results"] <= entry["starts"]
    first_report, final_report = (
        read(p / "student_rsi.json") for p in (min(directory.glob("checkpoint_*")), last / "latest")
    )
    for field in ("repeat_draws", "first_label_matches"):
        assert final_report[field][1] > first_report[field][1]
    initial_flow = np.array(first_report["flow_by_pool_target_phase"])
    final_flow = np.array(final_report["flow_by_pool_target_phase"])
    assert (final_flow - initial_flow)[1, 3].sum() > 0
    batch = verified_batches(directories)
    if technical:
        assert batch["invalid_transitions"] == 0
    assert all(read(segment / "summary.json")["frozen_verified"] for segment in directories)
    stages, resume_evaluations = checkpoint_reports(
        directories, start, validation, technical=technical
    )
    if not technical:
        assert len(stages) == 7
        assert all(abs(row["additional_s"] - 1800 * i) < 10 for i, row in enumerate(stages))
    candidate = max(stages[1:], key=lambda row: row["score"])
    best = load(last / "best.pt")["iteration"]
    return {
        "directory": str(directory),
        "continuations": [str(segment) for segment in continuations],
        "source_iteration": source["iteration"],
        "final_checkpoint": str((last / "latest").resolve()),
        "elapsed_s": elapsed,
        "best_iteration": best,
        "best_this_run_iteration": candidate["iteration"],
        "best_this_run_checkpoint": candidate["checkpoint"],
        "final_iteration": latest["iteration"],
        "batches": batch,
        "teacher_queue": check_queue(directories, len(training)),
        "rsi": final_report,
        "inventory": inventory,
        "evaluations": stages,
        "resume_evaluations": resume_evaluations,
        "training_layouts": training,
        "validation_layouts": validation,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("origin", "previous", "smoke", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--formal", type=Path)
    parser.add_argument("--continuation", action="append", type=Path, default=[])
    args = parser.parse_args()
    if args.continuation and args.formal is None:
        parser.error("--continuation requires --formal")
    torch.set_num_threads(1)
    previous = load(args.previous)
    anchor = verify_anchor(
        previous["anchor_reference"], args.origin, previous["contract"]["references"]
    )
    result = {
        "anchor": anchor,
        "technical": audit(args.smoke, previous, migration=True, technical=True),
    }
    if args.formal:
        result["formal"] = audit(
            args.formal, load(args.smoke / "latest/state.pt"), continuations=args.continuation
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
