#!/usr/bin/env python3
"""Count staged sampling provenance and summarize fixed evaluation checkpoints."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from supermimic.sugarv2.dynamic_reference import PLACE, TASK
from supermimic.sugarv2.student_gait_coverage import UNKNOWN, stage_key
from supermimic.sugarv2.tracking_rsi import PHASES


SOURCES = ("normal", "disturbed", "online", "gait_window", "teacher_recovery")


def load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def stream(path):
    with path.open() as source:
        for line in source:
            yield json.loads(line)


def histogram():
    return np.zeros(UNKNOWN + 1, dtype=np.int64)


def write(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False, default=lambda v: v.tolist()) + "\n")


def key(data):
    return stage_key(*(data[k] for k in ("target", "phase", "task", "command")))


class Inventory:
    def __init__(self):
        self.count = histogram()
        self.clips = defaultdict(set)

    def add(self, data):
        index, clip = key(data), data["clip"]
        self.count += index.bincount(minlength=len(self.count)).numpy()
        for phase, layout in torch.stack((index, clip), -1).unique(dim=0).tolist():
            if phase != UNKNOWN and layout >= 0:
                self.clips[phase].add(layout)

    def report(self):
        return {"rows": self.count, "layouts": [len(self.clips[i]) for i in range(len(self.count))]}


def fixed_inventory(root):
    meta = json.loads((root / "manifest.json").read_text())["train"]
    count = Inventory()
    for shard in meta["shards"]:
        count.add(load(root / shard["file"]))
    return count.report()


def archive_inventory(state, physical_pool):
    replay = state["replay"]["data"]
    keys = ("target", "phase", "task", "command", "clip")
    result = {}
    for name, mask in (
        ("online_student", ~replay["teacher_executed"]),
        ("ordinary_eligible", ~replay["teacher_executed"] & replay["recoverable_window"]),
        ("gait_window_eligible", replay["gait_window"] & ~replay["teacher_executed"] & replay["recoverable_window"]),
    ):
        count = Inventory()
        count.add({k: replay[k][mask] for k in keys})
        result[name] = count.report()
    teacher = state["gait_recovery"]["pool"]["data"]
    count = Inventory()
    if teacher:
        missing = torch.full_like(teacher["phase"], -1)
        count.add({k: teacher.get(k, missing) for k in keys})
    result["teacher_recovery"] = count.report()
    rsi = load(physical_pool)["starts"]
    inventory = Inventory()
    clip_meta = state["contract"]["references"]
    commands = []
    for row in clip_meta:
        with np.load(Path(row[0]) / "episode.npz", allow_pickle=False) as reference:
            commands.append(torch.from_numpy(reference["base_command_body"]))
    clip, frame, target, place, phase = [], [], [], [], []
    for bucket in rsi["online_pool"].values():
        for p, _, (chunk, index) in bucket:
            values = rsi["online_shards"][chunk]
            gate = values["gate"][index]
            clip.append(int(values["reference"][index]))
            frame.append(int(values["frame"][index]))
            phase.append(p)
            target.append(int(gate[TASK]))
            place.append(int(gate[PLACE]))
    inventory.add({"clip": torch.tensor(clip), "target": torch.tensor(target), "phase": torch.tensor(phase),
                   "task": torch.tensor(place)[:, None].expand(-1, 4),
                   "command": torch.stack([commands[c][f] for c, f in zip(clip, frame, strict=True)])})
    result["rsi_fixed"] = inventory.report()
    return result


def aggregate(run):
    per_target = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    collector = defaultdict(histogram)
    draws = np.zeros((len(SOURCES), UNKNOWN + 1), dtype=np.int64)
    updates = 0
    for row in stream(run / "training.jsonl"):
        for item in row["collection"]:
            per_target["student_visits"] += item["student_by_target"]
            per_target["events_by_place_direction"] += item["gait_event_by_group"]
            for name, values in item.get("gait_stage_collection", {}).items():
                collector[name] += values
        for loss in row["losses"]:
            sample = loss["sampling"]
            per_target["mixed_online_draws_including_windows"] += sample["by_target"]
            if "gait_stage_draws" in sample:
                draws += sample["gait_stage_draws"]
            updates += 1
    attempts, accepted, labels = np.zeros((3, 4, 4), dtype=np.int64)
    cases = defaultdict(set)
    total_labels = 0
    all_labels = True
    for row in stream(run / "teacher_gait_recovery.jsonl"):
        total_labels += row["new_labels"]
        for case in row["cases"]:
            index = (case["target"], case["group"])
            attempts[index] += 1
            accepted[index] += int(case["accepted"])
            all_labels &= "admitted_rows" in case
            labels[index] += case.get("admitted_rows", 0)
            if case["accepted"]:
                cases[index].add(case["clip"])
    return {"updates": updates, "per_target_or_group": per_target, "collection": collector,
            "draws": dict(zip(SOURCES, draws, strict=True)) if draws.any() else None,
            "teacher_attempts_target_group": attempts, "teacher_accepted_target_group": accepted,
            "teacher_label_total": total_labels, "teacher_labels_target_group": labels if all_labels else None,
            "teacher_accepted_layout_count_target_group": [[len(cases[i, j]) for j in range(4)] for i in range(4)]}


def evaluation(run, origin):
    stages = []
    for path in sorted(run.glob("development_*/results.json")):
        data = json.loads(path.read_text())
        rows = data["scenes"]
        record = {"iteration": data["iteration"], "minutes": (data["elapsed_s"] - origin) / 60,
                  "placements": sum(row["placements"] for row in rows),
                  "success": sum(row["success"] for row in rows),
                  "expert": data["expert_validation"]["all"], "layouts": [r["episode_id"] for r in rows]}
        record["by_target"] = [{
            "eligible": sum(row["ball_count"] > i for row in rows),
            **{k: sum(int(entry[k]) for row in rows for entry in row["per_target"] if entry["task"] == i)
               for k in ("assisted_capture", "lift", "placed")}
        } for i in range(4)]
        record["end_reasons"] = dict(Counter(row["end_reason"] for row in rows))
        stages.append(record)
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "pool", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--continued", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    origin = load(args.source / "latest/state.pt")
    historical = aggregate(args.source)
    historical["rsi_starts_by_target"] = origin["starts"]["rsi_targets"].tolist()
    write(args.output / "historical_coverage.json", {"iteration": origin["iteration"],
        "stage_columns": PHASES, "fixed": {
            "normal": fixed_inventory(args.pool / "normal/alignment"),
            "disturbed": fixed_inventory(args.pool / "disturbed"),
        }, "checkpoint_inventory": archive_inventory(origin, args.pool / "normal/pool.pt"),
        "history": historical})
    if args.continued:
        final = load(args.continued / "latest/state.pt")
        layout_counts = json.loads((args.continued / "latest/gait_coverage_layouts.json").read_text())
        write(args.output / "continued_coverage.json", {
            "stage_columns": PHASES, "source_iteration": origin["iteration"], "final_iteration": final["iteration"],
            "additional_seconds": final["elapsed_s"] - origin["elapsed_s"],
            "collection": aggregate(args.continued), "counts": layout_counts,
            "rsi_starts_by_target": (final["starts"]["rsi_targets"] - origin["starts"]["rsi_targets"]).tolist(),
            "evaluation": evaluation(args.continued, origin["elapsed_s"]),
        })


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
