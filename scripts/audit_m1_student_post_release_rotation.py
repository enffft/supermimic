#!/usr/bin/env python3
"""Summarize post-release rotations from saved M1 Student rollout traces."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PAIRS = np.asarray(((True, False, False, True), (False, True, True, False)))


def parse_mapping(values):
    result = {}
    for value in values:
        name, separator, filename = value.partition("=")
        if not separator or not name or name in result:
            raise ValueError(f"Expected unique NAME=FILE values, got {value!r}")
        result[name] = Path(filename)
    return result


def support_pair(contact):
    result = np.full(len(contact), -1, dtype=np.int8)
    for index, pair in enumerate(PAIRS):
        result[np.all(contact == pair, axis=1)] = index
    return result


def runs(mask):
    edges = np.r_[0, np.flatnonzero(mask[1:] != mask[:-1]) + 1, len(mask)]
    return [(int(edges[index]), int(edges[index + 1] - 1))
            for index in range(len(edges) - 1) if mask[edges[index]]]


def alternations(values):
    valid = values >= 0
    return int(np.sum(valid[1:] & valid[:-1] & (values[1:] != values[:-1])))


def analyze_trace(trace_path, reference_path):
    trace = np.load(trace_path)
    reference = np.load(reference_path)
    reference_pair = support_pair(reference["contact_mask"])
    actual_pair = support_pair(trace["wheel_contact"].astype(bool))
    turn_mask = np.abs(trace["command"][:, 2]) > 0.20
    turn_rows = []
    for turn_index, (start, end) in enumerate(runs(turn_mask), 1):
        frames = trace["control_frame"][start : end + 1].astype(int)
        planned = reference_pair[frames] >= 0
        actual = actual_pair[start : end + 1]
        yaw_command = trace["command"][start : end + 1, 2]
        actual_yaw = trace["state"][start : end + 1, 12]
        knee_error = trace["knee_target"][start : end + 1] - trace["knee_reference"][start : end + 1]
        row = {
            "turn": turn_index,
            "start_trace_frame": start,
            "end_trace_frame": end,
            "start_reference_frame": int(frames[0]),
            "end_reference_frame": int(frames[-1]),
            "task": sorted(set(trace["task"][start : end + 1].astype(int).tolist())),
            "four_contact_fraction": float(
                (trace["wheel_contact"][start : end + 1].sum(axis=1) == 4).mean()
            ),
            "actual_diagonal_fraction": float((actual >= 0).mean()),
            "planned_diagonal_fraction": float(planned.mean()),
            "planned_actual_pair_match": float(
                (actual[planned] == reference_pair[frames][planned]).mean()
            ) if planned.any() else None,
            "actual_alternations": alternations(actual),
            "planned_alternations": alternations(reference_pair[frames]),
            "yaw_command_mean": float(yaw_command.mean()),
            "yaw_rate_rmse": float(np.sqrt(np.mean((actual_yaw - yaw_command) ** 2))),
            "knee_target_reference_rmse": float(np.sqrt(np.mean(knee_error ** 2))),
            "max_wheel_clearance_mm": (trace["wheel_clearance"][start : end + 1].max(axis=0) * 1000).tolist(),
            "min_base_height_m": float(trace["qpos"][start : end + 1, 2].min()),
            "end_orientation_error_rad": float(trace["orientation_error_rad"][end]),
        }
        turn_rows.append(row)

    task_change = np.flatnonzero(trace["task"][1:] != trace["task"][:-1]) + 1
    switch = int(task_change[0]) if len(task_change) else None
    first_turn = turn_rows[2] if len(turn_rows) >= 3 else None
    mismatch = np.sqrt(np.mean((trace["knee_target"] - trace["knee_reference"]) ** 2, axis=1))
    mismatch_rows = np.flatnonzero((np.arange(len(mismatch)) >= (first_turn or {"start_trace_frame": 0})["start_trace_frame"]) & (mismatch > 0.10))
    strong_rows = np.flatnonzero((np.arange(len(mismatch)) >= (first_turn or {"start_trace_frame": 0})["start_trace_frame"]) & (mismatch > 0.30))
    summary = {
        "trace": str(trace_path),
        "reference": str(reference_path),
        "frames": len(trace["task"]),
        "placement_event_frames": np.flatnonzero(trace["event"][:, 3]).astype(int).tolist(),
        "task_switch_frames": task_change.astype(int).tolist(),
        "first_post_release_turn": first_turn,
        "first_post_release_knee_rmse_over_0.10": int(mismatch_rows[0]) if len(mismatch_rows) else None,
        "first_post_release_knee_rmse_over_0.30": int(strong_rows[0]) if len(strong_rows) else None,
        "orientation_at_first_post_release_turn_start_rad": (
            float(trace["orientation_error_rad"][first_turn["start_trace_frame"]]) if first_turn else None
        ),
        "turns": turn_rows,
    }
    return trace, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", action="append", required=True, metavar="NAME=NPZ")
    parser.add_argument("--reference", action="append", required=True, metavar="NAME=NPZ")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    traces = parse_mapping(args.trace)
    references = parse_mapping(args.reference)
    if set(traces) != set(references):
        raise ValueError("Trace and reference names must match")
    args.output.mkdir(parents=True, exist_ok=False)
    summaries = {}
    for name in traces:
        trace, summary = analyze_trace(traces[name], references[name])
        summaries[name] = summary
        fields = ["frame", "task", "phase", "control_frame", "omega", "yaw_rate", "orientation_error",
                  "knee_rmse", "four_contact", "diagonal", "base_height"]
        with (args.output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(fields)
            actual_pair = support_pair(trace["wheel_contact"].astype(bool))
            for frame in range(len(trace["task"])):
                writer.writerow((
                    frame, int(trace["task"][frame]), int(trace["phase"][frame]),
                    int(trace["control_frame"][frame]), float(trace["command"][frame, 2]),
                    float(trace["state"][frame, 12]), float(trace["orientation_error_rad"][frame]),
                    float(np.sqrt(np.mean((trace["knee_target"][frame] - trace["knee_reference"][frame]) ** 2))),
                    int(trace["wheel_contact"][frame].sum() == 4), int(actual_pair[frame] >= 0),
                    float(trace["qpos"][frame, 2]),
                ))
        fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True, layout="constrained")
        x = np.arange(len(trace["task"])) / 50
        axes[0].plot(x, trace["command"][:, 2], label="command yaw rate")
        axes[0].plot(x, trace["state"][:, 12], label="actual yaw rate")
        axes[0].set_ylabel("rad/s")
        axes[0].legend()
        axes[1].plot(x, trace["orientation_error_rad"], label="orientation error")
        axes[1].plot(x, np.sqrt(np.mean((trace["knee_target"] - trace["knee_reference"]) ** 2, axis=1)),
                     label="knee target RMSE")
        axes[1].set_ylabel("rad")
        axes[1].legend()
        axes[2].plot(x, (trace["wheel_contact"].sum(axis=1) == 4), label="four contacts")
        axes[2].plot(x, (actual_pair >= 0), label="actual diagonal")
        axes[2].set_ylim(-0.05, 1.05)
        axes[2].legend()
        axes[3].plot(x, trace["qpos"][:, 2], label="base height")
        axes[3].set_ylabel("m")
        axes[3].set_xlabel("seconds")
        axes[3].legend()
        for frame in summary["placement_event_frames"] + summary["task_switch_frames"]:
            for axis in axes:
                axis.axvline(frame / 50, color="black", alpha=.25, linewidth=.8)
        axes[0].set_title(name)
        fig.savefig(args.output / f"{name}.png", dpi=150)
        plt.close(fig)
    (args.output / "summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
