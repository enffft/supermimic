#!/usr/bin/env python3
"""Compare M1 grasp trajectories and tracking at common reference frames."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from supermimic.sugarv2.ball_teacher import TCP
from supermimic.sugarv2.dynamic_reference import REF_TCP

BEFORE = "#aa5518"
AFTER = "#146681"
EVENT_STYLES = {
    "grasp_start": ("Grasp start", "#585b62"),
    "grasp_end": ("Grasp end", "#585b62"),
    "wait_entry": ("Freeze", "#79549d"),
    "wait_resume": ("Resume", "#287749"),
    "true_grasp": ("True grasp", "#008376"),
    "safe_lift": ("Safe lift frame", "#526786"),
    "termination": ("Terminal", "#9e3b3b"),
}


def normal_pair(before, after):
    """Use the first live normal-tracking sample per task and reference frame."""
    indices = []
    for trace in (before, after):
        indices.append(trace["tracking_alive"] & ~trace["grasp_clock_frozen"])
    squared = [[], []]
    pairs_by_scene = []
    for col, reference in enumerate(before["reference_ids"]):
        times = [np.flatnonzero(mask[:, col]) for mask in indices]
        keys = [((trace["tracking_task"][ix, col].astype(np.int64) << 32) | trace["reference_frame"][ix, col])
                for ix, trace in zip(times, (before, after), strict=True)]
        common, a, b = np.intersect1d(*keys, return_indices=True)
        pairs_by_scene.append({"reference": str(reference), "frames": len(common)})
        for data, trace, t in zip(squared, (before, after), (times[0][a], times[1][b]), strict=True):
            actual, ref = trace["tracking_state"][t, col], trace["reference_state"][t, col]
            twist = trace["base_heading_velocity"][t, col] - trace["reference_heading_velocity"][t, col]
            wheel = trace["wheel_position_base_m"][t, col] - trace["reference_wheel_position_base_m"][t, col]
            yaw = trace["base_yaw_rad"][t, col] - trace["reference_base_yaw_rad"][t, col]
            data.append(np.column_stack((((actual[:, :2] - ref[:, :2])**2).sum(-1),
                                         np.arctan2(np.sin(yaw), np.cos(yaw))**2,
                                         (twist[:, :2]**2).sum(-1), twist[:, 2]**2,
                                         (wheel**2).sum(-1).mean(-1),
                                         ((actual[:, TCP] - ref[:, REF_TCP.start:REF_TCP.start + 3])**2).sum(-1))))
    names = ("base_xy_rmse_m", "base_yaw_rmse_rad", "base_planar_velocity_rmse_m_s", "base_yaw_rate_rmse_rad_s",
             "wheel_position_rmse_m", "tcp_rmse_m")
    totals = [dict(zip(names, np.sqrt(np.concatenate(data).mean(0)).tolist(), strict=True)) for data in squared]
    return dict(frames=sum(row["frames"] for row in pairs_by_scene), frames_by_scene=pairs_by_scene,
                before=totals[0], after=totals[1])


def select_scenes(episodes):
    """Prefer distinct grasp outcomes, then fill with different ball counts."""
    candidates = sorted(episodes, key=lambda row: (row["min_tcp_ball_m"], row["seed"]))
    selected = []
    for predicate in (lambda row: row["grasps"] > 0,
                      lambda row: row["grasp_wait_contact_successes"] > 0 and not row["grasps"],
                      lambda row: row["grasp_wait_timeouts"] > 0):
        subset = [row for row in candidates if row not in selected and predicate(row)]
        if subset:
            selected.append(subset[0])
    for row in sorted(candidates, key=lambda row: (-row["ball_count"], row["seed"])):
        if row not in selected and row["ball_count"] not in {r["ball_count"] for r in selected}:
            selected.append(row)
        if len(selected) >= 3:
            break
    return selected[:3]


def first_target(trace, col):
    active = trace["tracking_alive"][:, col]
    keep = active & (trace["tracking_task"][:, col] == 0)
    frames = trace["reference_frame"][keep, col]
    impact, close, lift = trace["tracking_events"][keep, col][0, :3]
    dt = float(trace["dt"])
    t = (np.flatnonzero(keep) + 1) * dt
    onset = t[frames >= impact]
    origin = onset[0] if len(onset) else impact * dt

    def time_for(mask):
        hits = t[mask]
        return float(hits[0]) if len(hits) else None

    events = dict(grasp_start=time_for(frames >= impact), grasp_end=time_for(frames >= close),
                  wait_entry=time_for(trace["grasp_wait_entry"][keep, col]),
                  wait_resume=time_for(trace["grasp_wait_resume"][keep, col]),
                  true_grasp=time_for(trace["true_grasp"][keep, col]), safe_lift=time_for(frames >= lift),
                  termination=time_for(trace["end_reason"][keep, col] > 0))
    window = (t >= origin - .8) & (t <= origin + 5.5)
    return keep, window, t[window] - origin, origin, events


def plot_grasps(before, after, rows, output):
    fig, axes = plt.subplots(5, len(rows), figsize=(4.6 * len(rows), 10), layout="constrained", squeeze=False, sharex="col")
    events_by_scene = []
    for i, row in enumerate(rows):
        ref = row["reference"]
        col = before["reference_ids"].tolist().index(ref)
        events = dict(reference=ref, seed=row["seed"], ball_count=row["ball_count"])
        for label, trace, color in (("Before", before, BEFORE), ("After", after, AFTER)):
            keep, window, t, origin, times = first_target(trace, col)
            events[label.lower()] = dict(seconds_from_spawn=times, alignment_seconds_from_spawn=float(origin))

            def series(key):
                return trace[key][keep, col][window]

            ax = axes[:, i]
            ax[0].plot(t, 1000. * series("jaw_actual_m"), color=color, label=f"{label} jaws")
            if label == "After":
                ax[0].plot(t, 1000. * series("jaw_reference_m"), color="#48494e", linestyle="--", label="Reference")
                ax[0].plot(t, 1000. * series("jaw_command_m"), color="#487e3d", linewidth=.9, label="Command")
                ax[0].plot(t, 1000. * series("jaw_residual_m"), color="#79549d", linewidth=.9, label="Residual")
            ax[1].plot(t, 1000. * series("tcp_ball_distance_m"), color=color)
            ax[2].step(t, series("finger_contact").all(-1).astype(int), where="post", color=color,
                       linestyle="--" if label == "Before" else "-")
            ax[3].plot(t, 1000. * series("ball_height_m"), color=color)
            ax[4].plot(t, series("reference_frame"), color=color)
            if not len(t):
                continue
            freezes_at_close = times["wait_entry"] == times["grasp_end"] and times["wait_entry"] is not None
            for key in EVENT_STYLES:
                instant = times[key]
                if (key == "grasp_end" and freezes_at_close) or instant is None or not t[0] <= instant - origin <= t[-1]:
                    continue
                name, event_color = EVENT_STYLES[key]
                if key == "wait_entry" and freezes_at_close:
                    name = "Grasp end / freeze"
                if key == "termination" and label == "After" and row["termination"] not in (
                    "task_completed", "completion_unretained",
                ):
                    name = "Reset"
                if label == "Before":
                    if key in ("grasp_start", "grasp_end"):
                        continue
                    event_color = BEFORE
                ax[4].axvline(instant - origin, color=event_color, linewidth=.8, alpha=.65,
                              linestyle=":" if label == "Before" else "--")
                ax[4].text(instant - origin, .04 if label == "After" else .46, name, rotation=90, fontsize=7,
                           color=event_color, transform=ax[4].get_xaxis_transform())
        axes[0, i].set_title(f"{row['ball_count']} ball · seed {row['seed']}")
        axes[2, i].set_yticks([0, 1])
        axes[-1, i].set_xlabel("Physical time from grasp start [s]")
        for plot in axes[:, i]:
            plot.grid(axis="y", color="#eaedf1", linewidth=.6)
        events_by_scene.append(events)
    for plot, text in zip(axes[:, 0], ("Jaw slide [mm]", "TCP–ball [mm]", "Dual contact", "Ball height [mm]", "Reference frame"),
                          strict=True):
        plot.set_ylabel(text)
    axes[0, 0].legend(fontsize=8, loc="best", frameon=False, ncols=2)
    fig.suptitle("M1 first grasp attempts in held-out scenes")
    fig.savefig(output / "grasp_interaction.png", dpi=145)
    plt.close(fig)
    return events_by_scene


def episode_summary(result, trace):
    rows = result["episodes"]
    active = trace["tracking_alive"]
    wait = trace["grasp_wait_duration_steps"]
    ended = wait[active & (wait > 0)] * float(trace["dt"])
    return dict(iteration=result["iteration"], cumulative_steps=result["cumulative_steps"],
                policy_contract=result["policy_contract"], assist_hold=result["assist_hold"],
                termination=dict(Counter(row["termination"] for row in rows)),
                grasp_scenes=sum(row["grasps"] > 0 for row in rows), placement_scenes=sum(row["placements"] > 0 for row in rows),
                assisted_scenes=sum(row["assist_engaged"] > 0 for row in rows),
                fall_scenes=sum(row["falls"] > 0 for row in rows),
                single_or_dual_contact_scenes=sum(row["any_contact_steps"] > 0 for row in rows),
                bilateral_contact_scenes=sum(row["bilateral_contact_steps"] > 0 for row in rows),
                **{key:sum(row[key] for row in rows) for key in (
                    "grasps", "placements", "retained_placements", "successes", "steps", "assist_engaged", "assist_releases",
                    "assist_drops", "grasp_wait_entries", "grasp_wait_contact_successes",
                    "grasp_wait_timeouts", "grasp_wait_released_then_lift_successes", "grasp_wait_frames")},
                elapsed_seconds_min=min(row["steps"] for row in rows) * float(trace["dt"]),
                elapsed_seconds_max=max(row["steps"] for row in rows) * float(trace["dt"]),
                grasp_wait_duration_mean_s=float(ended.mean()) if ended.size else None,
                grasp_wait_duration_median_s=float(np.median(ended)) if ended.size else None,
                tracking=result["tracking"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "before-evaluation", "after-evaluation", "output-dir"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    a, b = (json.loads(path.read_text()) for path in (args.before_evaluation, args.after_evaluation))
    if a["assist_hold"] != b["assist_hold"] or a["max_steps"] != b["max_steps"]:
        raise ValueError("Expected matching assistance and physical budget")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.before, allow_pickle=False) as files_a, np.load(args.after, allow_pickle=False) as files_b:
        before, after = dict(files_a), dict(files_b)
        for key in ("reference_ids", "dt", "initial_frame"):
            np.testing.assert_array_equal(before[key], after[key])
        stats = dict(before=episode_summary(a, before), after=episode_summary(b, after),
                     paired_normal_tracking=normal_pair(before, after),
                     plotted_grasps=plot_grasps(before, after, select_scenes(b["episodes"]), args.output_dir))
    (args.output_dir / "comparison.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
