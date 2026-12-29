#!/usr/bin/env python3
"""Verify actual M1 RSI/Anchor use, immutable labels, split, and resume state."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from supermimic.sugarv2.command_latent_data import digest
from supermimic.sugarv2.dynamic_reference import TASK
from supermimic.sugarv2.student_rsi import STUDENT_RSI_CONTRACT
from supermimic.sugarv2.tracking_validity import finite_rows

MIX = (614, 410, 384, 256, 256, 128)


def read(path):
    return json.loads(path.read_text())


def load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def stream(path):
    with path.open() as source:
        for line in source:
            yield json.loads(line)


def same(left, right, key="root"):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0, msg=key)
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), key
        for k in left:
            same(left[k], right[k], f"{key}.{k}")
    elif isinstance(left, (list, tuple)):
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            same(a, b, f"{key}.{i}")
    else:
        assert left == right, key


def verify_anchor(reference, origin, bank_paths):
    manifest_path = Path(reference["manifest"])
    manifest = read(manifest_path)
    path = manifest_path.parent / manifest["data_file"]
    assert digest(manifest_path) == reference["sha256"]
    assert digest(path) == manifest["data_sha256"]
    assert digest(origin) == manifest["source_sha256"]
    assert manifest["iteration"] == 30499
    frozen = load(path)
    online = load(origin)["replay"]["data"]
    good = (
        ~online["teacher_executed"]
        & online["recoverable_window"]
        & (online["frame"] >= 0)
        & (online["target"] >= 0)
        & (online["phase"] >= 0)
        & (online["phase"] < 8)
    )
    clip = online["clip"]
    assert clip.min() >= 0 and clip.max() < len(bank_paths)
    for i, ref in enumerate(bank_paths):
        record = read(Path(ref[0]) / "record.json")
        rows = clip == i
        with np.load(Path(ref[0]) / "episode.npz") as data:
            count = len(data["base_command_body"])
        good[rows] &= (online["frame"][rows] < count) & (
            online["target"][rows] < record["ball_count"]
        )
    for start in range(0, len(clip), 4096):
        rows = slice(start, start + 4096)
        good[rows] &= finite_rows(
            *(
                online[key][rows]
                for key in (
                    "history",
                    "task",
                    "command",
                    "teacher_latent",
                    "teacher_motion",
                    "tracking",
                )
            )
        )
    assert int(good.sum()) == len(frozen["history"]) == manifest["size"]
    for key in frozen:
        same(frozen[key], online[key][good], key)
    return {"data_sha256": manifest["data_sha256"], "rows": manifest["size"], **manifest["audit"]}


def verify_inventory(state, train_ids, validation_ids):
    assert not set(train_ids) & set(validation_ids)
    refs = state["contract"]["references"]
    assert len(refs) == len(train_ids)
    origins = state["student_rsi"]
    seen = set()
    inventory = np.zeros((2, 4, 8), dtype=int)
    completed = np.zeros((2, 4), dtype=int)
    for pool, entries in enumerate(origins["entries"]):
        windows = Counter()
        for job in entries.values():
            clip, target, phase = (job[k] for k in ("clip", "target", "phase"))
            assert 0 <= clip < len(train_ids)
            seen.add(train_ids[clip])
            snapshot = job["snapshot"]
            assert (
                int(snapshot["reference"][0]) == clip and int(snapshot["gate"][0, TASK]) == target
            )
            assert int(snapshot["frame"][0]) == job["frame"]
            assert snapshot["observation_history"].shape[1] == 10
            if target and int(snapshot["completed_balls"].sum()) >= target:
                completed[pool, target] += 1
            inventory[pool, target, phase] += 1
            windows[target, phase, job["bin"]] += 1
        assert inventory[pool].max() <= STUDENT_RSI_CONTRACT["per_target_phase"][pool]
        assert (
            max(windows.values(), default=0) <= STUDENT_RSI_CONTRACT["per_reference_window"][pool]
        )
    return {
        "inventory_by_pool_target_phase": inventory.tolist(),
        "starts_with_all_prior_balls_placed_by_pool_target": completed.tolist(),
        "snapshot_training_layouts": len(seen),
        "validation_layout_overlap": sorted(seen & set(validation_ids)),
    }


def audit_batches(directory, since):
    batches, transitions = 0, 0
    quotas = Counter()
    availability = np.zeros((4, 8), dtype=np.int64)
    terms = np.zeros(3)
    minute_buckets = {}
    for block in stream(directory / "training.jsonl"):
        transitions += block["valid_transitions"]
        end = block["elapsed_s"] - since
        period = max(0, int(np.ceil((end - 1.0) / 1800)) * 30)
        segment = minute_buckets.setdefault(period, {"updates": 0, "starts_s": end, "ends_s": end})
        segment["ends_s"] = end
        for row in block["losses"]:
            sample = row["sampling"]
            quota = tuple(sample["gait_pool_counts"])
            assert quota[-1] == sample["anchor_sample_count"] == MIX[-1] and sum(quota) == 2048
            assert quota[:2] == MIX[:2] and quota[3] <= MIX[3] and quota[4] <= MIX[4]
            joint = np.array(sample["anchor_by_target_phase"])
            assert joint.sum() == MIX[-1]
            np.testing.assert_array_equal(joint.sum(1), sample["anchor_by_target"])
            np.testing.assert_array_equal(joint.sum(0), sample["anchor_by_phase"])
            availability += joint
            terms += [row[key] for key in ("anchor_loss", "anchor_leg_rmse", "anchor_latent_mse")]
            batches += 1
            quotas[quota] += 1
            segment["updates"] += 1
    assert batches and quotas[MIX] > 0
    return {
        "batches": batches,
        "valid_transitions": transitions,
        "quota_counts": {" ".join(map(str, k)): v for k, v in quotas.items()},
        "anchor_by_target_phase": availability.tolist(),
        "mean_anchor_loss_leg_rmse_latent_mse": (terms / batches).tolist(),
        "segments": minute_buckets,
    }


def evaluation(directory, since, expected_ids):
    stages = []
    for path in sorted(directory.glob("development_*/results.json")):
        eval_data = read(path)
        rows = eval_data["scenes"]
        assert len(rows) == 20 and {r["episode_id"] for r in rows} == expected_ids
        assert all(not r["rsi_start"] and r["split"] == "validation" for r in rows)
        targets = np.zeros((4, 3), dtype=int)
        scenes = {}
        for row in rows:
            targets[: row["ball_count"], 0] += 1
            for target in row["per_target"]:
                targets[target["task"], 1] += target["lift"]
                targets[target["task"], 2] += target["placed"]
            scenes[row["episode_id"]] = {
                key: row[key]
                for key in (
                    "ball_count",
                    "first_lift",
                    "placements",
                    "success",
                    "end_reason",
                    "per_target",
                )
            }
        iteration = eval_data["iteration"]
        checkpoint = directory / f"checkpoint_{iteration:08d}"
        report = read(checkpoint / "student_rsi.json") if checkpoint.is_dir() else None
        stages.append(
            {
                "iteration": iteration,
                "additional_s": eval_data["elapsed_s"] - since,
                "checkpoint": str(checkpoint),
                "score": eval_data["score"],
                "first_assisted_capture": sum(row["first_assisted_capture"] for row in rows),
                "success": sum(row["success"] for row in rows),
                "placement_count": sum(row["placements"] for row in rows),
                "per_target_possible_lift_placed": targets.tolist(),
                "fixed_anchor_probe": eval_data.get("fixed_anchor_probe"),
                "cumulative_rsi": {
                    key: report[key]
                    for key in (
                        "starts",
                        "actual_fraction",
                        "flow_by_pool_target_phase",
                        "teacher_attempted_accepted",
                        "repeat_draws",
                        "first_label_matches",
                    )
                }
                if report is not None
                else None,
                "scenes": scenes,
            }
        )
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", type=Path, required=True)
    parser.add_argument("--smoke", type=Path, required=True)
    parser.add_argument("--smoke-extension", type=Path)
    parser.add_argument("--train", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    original = load(args.origin)
    since = original["elapsed_s"]
    contract = read(args.smoke / "student_rsi_resume.json")
    train, validation = (contract[f"{name}_layout_ids"] for name in ("training", "validation"))
    anchor = verify_anchor(
        contract["anchor_reference"], args.origin, original["contract"]["references"]
    )
    result = {
        "origin_iteration": original["iteration"],
        "origin_elapsed_s": since,
        "training_layout_count": len(train),
        "validation_layout_ids": validation,
        "anchor": anchor,
        "runs": [],
    }
    previous = None
    technical = [args.smoke]
    if args.smoke_extension is not None:
        technical.append(args.smoke_extension)
    for directory in (*technical, *args.train):
        first = min(directory.glob("checkpoint_*"))
        initial = load(first / "state.pt")
        terminal = load(directory / "latest/state.pt")
        assert (
            initial["student_rsi_interval_origin"]
            == terminal["student_rsi_interval_origin"]
            == since
        )
        assert (
            initial["anchor_reference"]
            == terminal["anchor_reference"]
            == contract["anchor_reference"]
        )
        if previous is not None:
            for key in ("student_rsi", "anchor_reference", "physical"):
                same(previous[key], initial[key], key)
        previous = terminal
        inventory = verify_inventory(terminal, train, validation)
        batches = audit_batches(directory, since)
        teacher = Counter()
        lead = Counter()
        recovery_log = directory / "teacher_gait_recovery.jsonl"
        for row in stream(recovery_log) if recovery_log.exists() else ():
            for case in row["cases"]:
                key = case.get("trigger", "legacy")
                teacher[f"{key}_attempts"] += 1
                teacher[f"{key}_accepts"] += case["accepted"]
                teacher[f"{key}_failure_rsi"] += case["failure_rsi_id"] is not None
                assert 0 <= case["clip"] < len(train)
                if case["failure_rsi_id"] is not None:
                    assert case["accepted"] and case["admitted_rows"] > 0
                    lead[case["lead_steps"]] += 1
        report = read(directory / "latest/student_rsi.json")
        assert report["starts"]["student_visited"] and report["first_label_matches"][0]
        if directory == technical[-1] or directory in args.train:
            assert report["starts"]["student_failure"] and report["first_label_matches"][1]
            assert report["repeat_draws"][1]
        assert not inventory["validation_layout_overlap"]
        result["runs"].append(
            {
                "directory": str(directory),
                "resumed_physical_and_pools_exactly": directory != args.smoke,
                "inventory": inventory,
                "rsi": report,
                "batches": batches,
                "teacher_cases": teacher,
                "accepted_failure_rsi_by_lead_steps": lead,
                "evaluation": evaluation(directory, since, set(validation)),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
