"""Summarize audited Go2w Piper bottle episodes and create offline review plots."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from . import BOTTLE_TASKS


def tabletop_crossings(root, rows, output):
    """Measure whole bottle clearance as its footprint passes each tabletop edge."""
    import numpy as np

    from .scene import inverse, supported_bottom, transform

    fields = ("task", "episode_id", "table", "event_frame", "edge_clearance_m")
    with (output / "tabletop_crossings.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            episode = root / row["directory"]
            scene = json.loads((episode / "scene.json").read_text())
            if not scene["static_entities"]:
                continue
            events = json.loads((episode / "task_events.json").read_text())
            marks = {event["name"]: event["frame"] for event in events}
            obj = scene["movable_objects"][0]
            radius = obj["parts"][0]["size"][0]
            with np.load(episode / "episode.npz", allow_pickle=False) as data:
                track = data["object_reference_poses"][:, 0]
            bottom = supported_bottom(track, obj["parts"])
            for table in scene["static_entities"]:
                top = table["parts"][0]
                axes = transform(np.asarray(table["pose"]), np.asarray(top["pose"]))
                local_xy = transform(inverse(axes), track)[:, :2]
                offset = np.maximum(abs(local_xy) - np.asarray(top["size"][:2]), 0)
                overlap = np.linalg.norm(offset, axis=1) <= radius
                if table["entity_id"] == "source_table":
                    start, end = marks["lift_end"], marks["touchdown"]
                    outside = np.flatnonzero(~overlap[start:end])
                    frame = max(start, start + int(outside[0]) - 1) if len(outside) else None
                else:
                    start, end = marks["transport_start"], marks["touchdown"] + 1
                    inside = np.flatnonzero(overlap[start:end])
                    frame = start + int(inside[0]) if len(inside) else None
                writer.writerow(dict(task=row["task"], episode_id=row["episode_id"], table=table["entity_id"],
                                     event_frame=frame,
                                     edge_clearance_m=bottom[frame] - table["support_surface"] if frame is not None else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    root, output = args.motion_bank, args.output
    rows = [json.loads(line) for line in (root / "index.jsonl").read_text().splitlines() if line]
    if not rows:
        parser.error("The bank has no accepted episodes")
    summary = json.loads((root / "summary.json").read_text())
    if len(rows) != summary["accepted"]:
        parser.error("The index and summary differ. Run this report after generation finishes.")
    qualities = [json.loads((root / row["directory"] / "quality.json").read_text()) for row in rows]
    quality = {f"{row['task']}/{row['episode_id']}": result for row, result in zip(rows, qualities)}
    output.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "index.jsonl", "summary.json"):
        (output / name).write_bytes((root / name).read_bytes())
    tabletop_crossings(root, rows, output)

    labels = ["Floor → floor", "Floor → table", "Table → floor", "Table → table"]
    colors = ["#355f9d", "#258479", "#9b5a36", "#736298"]
    short = ["F2F", "F2T", "T2F", "T2T"]
    groups = [[row for row in rows if row["task"] == task] for task in BOTTLE_TASKS]
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#243842", "figure.facecolor": "#f9f8f4", "axes.facecolor": "#f9f8f4"})

    def save(fig, name):
        fig.savefig(output / name, dpi=155, bbox_inches="tight")
        plt.close(fig)

    fields = ("task", "accepted", "attempted", "acceptance_rate", "mean_duration_s", "min_clearance_m",
              "j2_peak_rad_s", "j2_peak_rad_s2", "typical_episode", "min_clearance_episode",
              "min_joint_margin_episode", "peak_j2_episode")
    with (output / "task_quality.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for task in BOTTLE_TASKS:
            writer.writerow({"task": task, **summary["tasks"][task]})

    height, ax = plt.subplots(1, 2, figsize=(10.4, 4.5), layout="constrained")
    positions, xy = plt.subplots(2, 2, figsize=(9, 8), layout="constrained", sharex=True, sharey=True)
    for i, (group, name, color, axes) in enumerate(zip(groups, labels, colors, xy.ravel())):
        if not group:
            continue
        src, dst = ([row[key] for row in group] for key in ("source_support_height_m", "target_support_height_m"))
        ax[0].scatter(src, dst, s=28, color=color, label=name, alpha=.78)
        for key, point, marker in (("robot_initial_pose", "Robot start", "x"),
                                   ("object_initial_pose", "Bottle", "o"), ("object_target_pose", "Target", "^")):
            values = np.array([row[key][:2] for row in group])
            axes.scatter(*values.T, s=22, alpha=.7, label=point, marker=marker)
        axes.set_title(name, loc="left")
        axes.set_aspect("equal", "box")
        axes.grid(alpha=.22)
        axes.set(xlabel="World X (m)", ylabel="World Y (m)")
        if i == 0:
            axes.legend(loc="upper right", frameon=False, fontsize=8)
    ax[0].plot([.29, .60], [.29, .60], color="#8f969b", ls="--", lw=1)
    ax[0].set(xlabel="Source support height (m)", ylabel="Target support height (m)")
    ax[0].legend(frameon=False, fontsize=8)
    for key, title, color in (("source_support_height_m", "Source tables", colors[0]),
                              ("target_support_height_m", "Target tables", colors[1])):
        ax[1].hist([row[key] for row in rows if row[key] > 0.], bins=np.linspace(.32, .56, 13),
                   alpha=.55, label=title, color=color)
    ax[1].set(xlabel="Table height (m)", ylabel="Accepted episodes")
    ax[1].legend(frameon=False)
    save(height, "table_heights.png")
    save(positions, "layout_distribution.png")

    joints = [f"joint{i}" for i in range(1, 7)]
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4), layout="constrained")
    for plot, key, title in zip(ax, ("joint_peak_speed_rad_s", "joint_peak_acceleration_rad_s2"),
                                ("Peak angular speed (rad/s)", "Peak angular acceleration (rad/s²)")):
        plot.boxplot([[q[key][joint] for q in qualities] for joint in joints], tick_labels=[f"J{i}" for i in range(1, 7)])
        plot.set_ylabel(title)
        plot.grid(axis="y", alpha=.22)
    save(fig, "arm_joint_peaks.png")

    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4), layout="constrained")
    for plot, key, title, scale in (
        (ax[0], "min_joint_margin_rad", "Minimum joint-limit margin (degrees)", 180 / np.pi),
        (ax[1], "min_clearance_m", "Minimum measured clearance (mm)", 1000),
    ):
        values = [[row[key] * scale for row in group] for group in groups]
        plot.boxplot(values, tick_labels=short)
        plot.set_ylabel(title)
        plot.grid(axis="y", alpha=.22)
    save(fig, "joint_margin_and_clearance.png")

    lying = [quality[f"{row['task']}/{row['episode_id']}"]["bottle_transfer"] for row in rows
             if row["source_orientation"] == "lying"]
    if lying:
        fig, ax = plt.subplots(1, 2, figsize=(10.2, 4), layout="constrained")
        for plot, key, title in (
            (ax[0], "reorientation_angle_deg", "Lying-to-upright angle (degrees)"),
            (ax[1], "bottle_final_tilt_deg", "Final vertical error (degrees)"),
        ):
            plot.scatter(range(1, len(lying) + 1), [bottle[key] for bottle in lying], s=20, color=colors[1])
            plot.set(xlabel="Accepted lying episode", ylabel=title)
            plot.ticklabel_format(useOffset=False)
            plot.grid(alpha=.2)
        save(fig, "bottle_reorientation.png")

    failures = Counter()
    for task in summary["tasks"].values():
        failures.update(task["failure_reasons"])
    fig, ax = plt.subplots(figsize=(8.6, 4.4), layout="constrained")
    if failures:
        items = failures.most_common()
        ax.barh([name for name, _ in items], [count for _, count in items], color="#7e5550")
        ax.invert_yaxis()
    else:
        ax.text(.5, .5, "No rejected episodes", transform=ax.transAxes, ha="center")
    ax.set_xlabel("Rejected attempts")
    save(fig, "rejection_reasons.png")


if __name__ == "__main__":
    main()
