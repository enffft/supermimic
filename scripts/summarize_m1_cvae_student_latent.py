#!/usr/bin/env python3
"""Quantify same-state CVAE predictions and render the physical branches."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit_m1_teacher_student_latent import DIAGONALS, write
from render_m1_teacher_student_latent import render_video
from supermimic.sugarv2.command_latent import ACTION_GROUPS
from supermimic.sugarv2.dynamic_reference import DT

STAGES = ("all", "approach_turn", "grasp_lift", "transport", "align_place", "second_approach")
TRACKING = ("xy_mm", "yaw_deg", "tcp_mm")
ACTIONS = tuple(ACTION_GROUPS)
MODES = ("student", "oracle_motion", "teacher", "reference_jaw")
COLORS = dict(zip(MODES, ("#b45f2a", "#167c8c", "#4c50a9", "#7b3f98"), strict=True))


def load(path):
    with np.load(path) as source:
        return {key: source[key] for key in source.files}


def runs(folder):
    return [(row, load(folder / row["trace"])) for row in json.loads((folder / "runs.json").read_text())]


def errors(trace):
    latent = np.square(trace["student_latent"] - trace["teacher_latent"]).mean(-1)
    action = np.square(trace["student_motion"] - trace["paired_teacher_motion"])
    result = {"latent": latent} | {
        key: action[:, list(group)].mean(-1) * (1e6 if key == "jaw" else 1)
        for key, group in ACTION_GROUPS.items()
    }
    if "xy_error" in trace:
        result.update(zip(TRACKING, (
            (trace["xy_error"] * 1000) ** 2,
            np.degrees(trace["yaw_error"]) ** 2,
            (trace["tcp_reference_error"] * 1000) ** 2,
        ), strict=True))
    return result


def masks(trace):
    phase = trace["phase"]
    return dict(zip(STAGES, (
        np.ones(len(phase), dtype=bool), phase <= 1,
        (phase == 2) | (phase == 3), phase == 4, (phase == 5) | (phase == 6),
        (trace["task"] == 1) & (phase <= 1),
    ), strict=True))


def metrics(values):
    return {"rows": len(values["latent"]),
            "latent_mse": float(np.mean(values["latent"])),
            "latent_rmse_median": float(np.sqrt(np.median(values["latent"]))),
            "latent_rmse_p95": float(np.sqrt(np.quantile(values["latent"], .95))),
            **{key + "_rmse": float(np.sqrt(np.mean(error))) for key, error in values.items()
               if key != "latent"}}


def pooled(dataset, stage):
    groups = []
    for _, trace in dataset:
        keep = masks(trace)[stage] & trace.get("valid", True)
        if keep.any():
            groups.append({key: value[keep] for key, value in errors(trace).items()})
    return {key: np.concatenate([g[key] for g in groups]) for key in groups[0]} if groups else None


def per_distribution(fixed, teacher, student):
    populations = {"fixed_expert": [({}, fixed)], "teacher_closed_loop": teacher, "student_closed_loop": student}
    totals = {}
    for population, dataset in populations.items():
        totals[population] = {stage: metrics(values) for stage in STAGES
                              if (values := pooled(dataset, stage)) is not None}
    expert = pooled(populations["fixed_expert"], "all")
    reference = float(expert["latent"].mean())
    pupil = pooled(student, "all")
    low = pupil["latent"] <= reference
    thresholds = {key: float(np.quantile(expert[key], .95)) for key in ACTIONS}
    mismatch = {
        "threshold_latent_mse": reference, "low_latent_student_frames": int(low.sum()),
        "expert_action_p95_per_step_rmse": {key: value**.5 for key, value in thresholds.items()},
        "above_action_p95_among_low_latent": {
            key: int((low & (pupil[key] > cut)).sum()) for key, cut in thresholds.items()
        },
    }
    examples = {}
    for key in ACTIONS:
        candidates = []
        for row, trace in student:
            e = errors(trace)
            ids = np.flatnonzero(trace["valid"] & (e["latent"] <= reference) & (e[key] > thresholds[key]))
            if len(ids):
                i = ids[e[key][ids].argmax()]
                candidates.append(dict(episode=row["episode"], tick=int(i), phase=int(trace["phase"][i]),
                                       task=int(trace["task"][i]) + 1, latent_mse=float(e["latent"][i]),
                                       action_step_rmse=float(e[key][i]**.5)))
        if candidates:
            examples[key] = max(candidates, key=lambda r: r["action_step_rmse"])
    mismatch["examples"] = examples
    return totals, mismatch


def severe_windows(student):
    edges = (0, 1, 3, 5, 10)
    results = []
    for start, end in zip(edges[:-1], edges[1:], strict=True):
        groups = []
        for row, trace in student:
            if row["reason"] != "severe_tracking":
                continue
            before = (len(trace["valid"]) - 1 - np.arange(len(trace["valid"]))) * DT
            keep = trace["valid"] & (before >= start) & (before < end)
            groups.append({key: value[keep] for key, value in errors(trace).items()})
        results.append({"seconds_before_termination": [start, end], "layouts": len(groups),
                        **metrics({key: np.concatenate([g[key] for g in groups]) for key in groups[0]})})
    return results


def milestones(trace, task):
    valid = (trace["task"] == task) & trace["valid"]
    eligible = valid & trace["eligible"]
    phases = {}
    for key, mask in (("inside_45mm", eligible & (trace["tcp_ball_distance"] <= .045)),
                      ("capture", valid & trace["assist"][:, 0]),
                      ("lift", valid & trace["events"][:, 1]), ("place", valid & trace["events"][:, 3])):
        indices = np.flatnonzero(mask)
        phases[key + "_s"] = float(trace["time_s"][indices[0]]) if len(indices) else None
    eligible_rows = np.flatnonzero(eligible)
    closest = eligible_rows[np.argmin(trace["tcp_ball_distance"][eligible])] if len(eligible_rows) else None
    return {
        "reached": bool(valid.any()), **phases,
        "inside_45mm_frames": int((eligible & (trace["tcp_ball_distance"] <= .045)).sum()),
        "joint_capture_eligible_frames": int((valid & trace["joint_capture_eligible"]).sum()),
        "min_tcp_ball_mm": float(trace["tcp_ball_distance"][closest] * 1000) if closest is not None else None,
        "jaw_at_min_distance_mm": float(trace["executed_jaw"][closest] * 1000) if closest is not None else None,
        "reference_jaw_at_min_distance_mm": (
            float(trace["paired_teacher_motion"][closest, -1] * 1000) if closest is not None else None
        ),
    }


def branch_summary(row, trace):
    vals = errors(trace)
    short = {}
    for seconds in (0, .25, .5, 1, 2):
        i = round(seconds / DT)
        short[str(seconds)] = {key: float(vals[key][i]**.5) for key in TRACKING} if (
            i < len(trace["valid"]) and trace["valid"][i]) else None
    # Use the first two seconds for the local physical response. Terminal
    # branches contribute their actual valid prefix and retain the sample count.
    window = trace["valid"] & (trace["time_s"] < 2)
    turn = window & (np.abs(trace["reference_yaw_rate"]) >= .20) & ~trace["planned_contact"].all(-1)
    contact = trace["wheel_contact"][turn]
    air = ~contact & (trace["wheel_clearance"][turn] > .003)
    swing = ~trace["planned_contact"][turn]
    diagonals = (contact[:, None] == DIAGONALS).all(-1) & (air[:, None] | DIAGONALS).all(-1)
    return row | {
        "invalid_frames": int((~trace["valid"]).sum()),
        "success": bool((trace["events"][:, 4] & trace["valid"]).any()),
        "drops": int((trace["assist"][:, 3] & trace["valid"]).sum()),
        "new_placements": int((trace["events"][:, 3] & trace["valid"]).sum()),
        "short_response": short,
        "tracking_0_2s": {key: float(np.sqrt(vals[key][window].mean())) for key in TRACKING},
        "rotation_0_2s": {
            "frames": int(turn.sum()),
            "diagonal_fraction": float(diagonals.any(-1).mean()) if turn.any() else None,
            "swing_recall": float(air[swing].mean()) if swing.any() else None,
            "four_contact_fraction": float(contact.all(-1).mean()) if turn.any() else None,
        },
        "targets": {str(i + 1): milestones(trace, i) for i in range(4)},
    }


def compare_restored_student(birth, takeovers):
    originals = {row["episode"]: (row, trace) for row, trace in birth}
    comparisons = []
    for row, restored in takeovers:
        if row["policy"] != "student":
            continue
        original, trace = originals[row["episode"]]
        start = row["step"]
        steps = min(51, len(restored["frame"]), len(trace["frame"]) - start)
        comparisons.append({
            "snapshot_id": row["snapshot_id"], "episode": row["episode"], "label": row["label"],
            "original_reason": original["reason"], "restored_reason": row["reason"],
            "original_remaining_steps": len(trace["frame"]) - start, "restored_steps": len(restored["frame"]),
            "first_motor_max_abs": float(np.abs(restored["motor23"][0] - trace["motor23"][start]).max()),
            "qpos_max_abs_first_second": float(np.abs(restored["qpos"][:steps] -
                                                      trace["qpos"][start:start + steps]).max()),
        })
    return comparisons


def plot_populations(out, totals, severe):
    keys = ("latent_mse", "leg_rmse", "wheel_rmse", "arm_rmse", "jaw_rmse", "tcp_mm_rmse")
    labels = ("Latent MSE", "Leg RMSE (rad)", "Wheel RMSE (rad/s)",
              "Arm RMSE (rad)", "Jaw RMSE (mm)", "TCP tracking RMSE (mm)")
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    for axis, key, title in zip(axes.flat, keys, labels, strict=True):
        for name, data in totals.items():
            axis.plot(range(len(STAGES)), [data.get(stage, {}).get(key, np.nan) for stage in STAGES],
                      "o-", label=name.replace("_", " "))
        axis.set_xticks(range(len(STAGES)), ["All", "Approach", "Grasp/lift", "Carry", "Align/place", "2nd approach"],
                        rotation=27, ha="right")
        axis.set_title(title)
        axis.grid(alpha=.2)
    axes[0, 0].set_yscale("log")
    axes[0, 0].legend(fontsize=8)
    fig.savefig(out / "phase_errors.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    values = list(reversed(severe))
    ticks = [f"{r['seconds_before_termination'][1]}–{r['seconds_before_termination'][0]} s" for r in values]
    for axis, key, title in zip(axes.flat, keys, labels, strict=True):
        axis.plot(ticks, [r[key] for r in values], "o-", color=COLORS["student"])
        axis.set_title(title)
        axis.grid(alpha=.2)
    fig.suptitle("Student states before severe tracking termination")
    fig.savefig(out / "before_severe.png", dpi=150)
    plt.close(fig)


def plot_takeover(path, entries):
    keys = ("latent", *ACTIONS, *TRACKING)
    fig, axes = plt.subplots(4, 2, figsize=(12, 10), layout="constrained", sharex=True)
    axis_labels = ("Prior–Posterior RMS", "Leg action gap (rad)", "Wheel action gap (rad/s)",
                   "Arm action gap (rad)", "Jaw action gap (mm)", "XY tracking (mm)", "Yaw tracking (°)",
                   "TCP tracking (mm)")
    for row, trace in entries:
        e = errors(trace)
        t = trace["time_s"]
        keep = trace["valid"] & (t <= 12)
        for axis, key, label in zip(axes.flat, keys, axis_labels, strict=True):
            axis.plot(t[keep], np.sqrt(e[key][keep]), label=row["policy"].replace("_", " "),
                      color=COLORS[row["policy"]], alpha=.85)
            axis.set_ylabel(label)
            axis.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.supxlabel("Physical time since takeover (s)")
    fig.suptitle(f"Layout {entries[0][0]['episode']} · {entries[0][0]['label'].replace('_', ' ')}")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(root, videos):
    fixed = load(root / "fixed_expert.npz")
    teacher, student, takeover = (runs(root / folder) for folder in ("teacher", "student", "takeovers"))
    extra = runs(root / "jaw_only") if (root / "jaw_only/runs.json").exists() else []
    stats, mismatch = per_distribution(fixed, teacher, student)
    severe = severe_windows(student)
    write(root / "distributions.json", stats)
    write(root / "low_latent_action_examples.json", mismatch)
    write(root / "before_severe.json", severe)
    write(root / "restore_continuation.json", compare_restored_student(student, takeover))
    for name, group in (("teacher", teacher), ("student", student), ("takeovers", takeover + extra)):
        write(root / f"{name}_summary.json", [branch_summary(r, trace) for r, trace in group])
    step_errors = {f"{name}_{r['episode']}_{key}": values for name, group in (
        ("teacher", teacher), ("student", student)) for r, trace in group
        for key, values in (errors(trace) | {k: trace[k] for k in ("phase", "task", "frame", "valid")}).items()}
    np.savez_compressed(root / "per_step_errors.npz", **step_errors)
    visuals = root / "visuals"
    visuals.mkdir(exist_ok=True)
    plot_populations(visuals, stats, severe)
    for i in sorted({row["snapshot_id"] for row, _ in takeover}):
        group = [(r, t) for r, t in takeover + extra if r["snapshot_id"] == i]
        name = f"{group[0][0]['episode']}_{group[0][0]['label']}"
        plot_takeover(visuals / (name + ".png"), group)
        if name in videos:
            render_video(root, visuals, [r for r, _ in group if r["policy"] in MODES[:3]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--videos", nargs="*", default=[])
    args = parser.parse_args()
    main(args.run, args.videos)
