#!/usr/bin/env python3
"""Summarize fixed and fresh M1 residual-policy runs and plot the grasp clock."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from scipy.spatial.transform import Rotation

from audit_m1_grasp_posture import compare as compare_posture
from compare_m1_dynamic_wheels import compare as compare_wheels
from supermimic.sugarv2.ball_teacher import BALL, TCP
from supermimic.sugarv2.dynamic_reference import REF_TCP

EVENTS = (
    "targets", "grasps", "hold_2s", "placements", "retained_placements", "successes", "falls",
    "assist_engaged", "assist_releases", "assist_drops",
    "grasp_wait_contact_successes", "grasp_wait_timeouts", "basket_heading_entries", "basket_heading_resumes",
    "basket_heading_timeouts",
)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def scene_ids(evaluation):
    return [(row["reference"], row["seed"], row["ball_count"]) for row in evaluation["episodes"]]


def summarize_episodes(rows):
    return dict(scenes=len(rows), required_balls=sum(row["ball_count"] for row in rows),
                terminal_reasons=dict(Counter(row["termination"] for row in rows)),
                any_contact_scenes=sum(row["any_contact_steps"] > 0 for row in rows),
                bilateral_contact_scenes=sum(row["bilateral_contact_steps"] > 0 for row in rows),
                any_contact_frames=sum(row["any_contact_steps"] for row in rows),
                bilateral_contact_frames=sum(row["bilateral_contact_steps"] for row in rows),
                grasp_scenes=sum(row["grasps"] > 0 for row in rows),
                placement_scenes=sum(row["placements"] > 0 for row in rows),
                **{key: sum(row.get(key, 0) for row in rows) for key in EVENTS})


def summarize(evaluation):
    rows = evaluation["episodes"]
    summary = summarize_episodes(rows)
    return dict(iteration=evaluation["iteration"], steps=evaluation["cumulative_steps"],
                assist_hold=evaluation["assist_hold"], **summary,
                by_ball_count={str(n): summarize_episodes([row for row in rows if row["ball_count"] == n])
                               for n in range(1, 5)},
                tracking=evaluation["tracking"], motor_tracking=evaluation.get("motor_tracking"))


def body_relative_tcp_rmse(trace, mask):
    state, target = trace["tracking_state"][mask], trace["reference_state"][mask]

    def local(root, tcp):
        attitude = Rotation.from_quat(root[:, 3:7], scalar_first=True)
        return attitude.apply(tcp - root[:, :3], inverse=True)

    error = local(state, state[:, TCP]) - local(target, target[:, REF_TCP][:, :3])
    return float(np.sqrt(np.square(error).sum(-1).mean()))


def trace_metrics(trace, geometry):
    alive = trace["tracking_alive"]
    contacts = trace["wheel_ground_contact"][alive]
    wheel_slip = trace["wheel_lateral_slip_m_s"][alive]
    waiting = alive & trace["grasp_clock_frozen"]
    recorded_best = trace["tcp_ball_distance_m"]
    entry = trace["grasp_wait_entry"] & alive
    ball = trace["tracking_state"][..., BALL]
    basket = np.asarray(geometry["basket_pose"][:3])
    half = np.asarray(geometry["basket_inner_size"]) / 2
    radius = geometry["balls"][0]["radius"]
    above_opening = (np.abs(ball[..., :2] - basket[:2]) + radius <= half).all(-1)
    above_opening &= ball[..., 2] - radius > basket[2] + geometry["basket_height"]
    transport = []
    for col in range(alive.shape[1]):
        targets = trace["tracking_task"][:, col]
        reached = 0
        for target in np.unique(targets[alive[:, col]]):
            keep = alive[:, col] & (targets == target)
            grasped = np.maximum.accumulate(keep & trace["true_grasp"][:, col])
            released = np.maximum.accumulate(keep & trace["released"][:, col])
            reached += bool((keep & grasped & ~released & above_opening[:, col]).any())
        transport.append(reached)
    durations = trace["grasp_wait_duration_steps"][alive]
    durations = durations[durations > 0]
    result = dict(transport_to_opening_balls=sum(transport), transport_scenes=sum(n > 0 for n in transport),
                  wheels_contact_rate=float(contacts.mean()), four_wheels_contact_rate=float(contacts.all(-1).mean()),
                  peak_wheel_clearance_m=float(trace["wheel_clearance_m"][alive].max()),
                  ground_lateral_slip_rms_m_s=float(np.sqrt(np.square(wheel_slip[contacts]).mean())),
                  body_relative_tcp_rmse_m=body_relative_tcp_rmse(trace, alive),
                  grasp_wait_duration_mean_s=float(durations.mean() * trace["dt"]) if len(durations) else None,
                  median_tcp_ball_at_grasp_wait_entry_m=float(np.median(recorded_best[entry])) if entry.any() else None)
    if waiting.any():
        result["grasp_wait_body_relative_tcp_rmse_m"] = body_relative_tcp_rmse(trace, waiting)
        result["grasp_wait_jaw_median_m"] = {
            name: float(np.median(trace[f"jaw_{name}_m"][waiting]))
            for name in ("reference", "command", "actual", "residual")
        }
    return result


def plot_clock(trace, examples, output, tolerance_deg):
    fig, axes = plt.subplots(5, len(examples), figsize=(5.7 * len(examples), 9), sharex="col",
                             squeeze=False, layout="constrained")
    states = (
        ("grasp_clock_frozen", "Grasp wait", "#edc778"),
        ("basket_heading_frozen", "Heading wait", "#8bbcda"),
    )
    events = (
        ("grasp_wait_resume", "Grasp clock resumes", "#077653"),
        ("basket_heading_resume", "Heading clock resumes", "#285c88"),
        ("true_grasp", "Physical grasp", "#32804c"),
        ("released", "Release", "#8658a5"),
        ("placed", "Placement", "#403595"),
    )
    chosen = []
    for col, row in enumerate(examples):
        index = trace["reference_ids"].tolist().index(row["reference"])
        keep = trace["tracking_alive"][:, index]
        time = trace["physical_time_s"][keep]

        def data(key):
            return trace[key][keep, index]

        clock, stage, aim, distance, contacts = axes[:, col]
        clock.plot(time, data("reference_frame"), color="#334e68")
        for key, label, color in states:
            mask = data(key)
            if mask.any():
                clock.fill_between(time, 0., 1., where=mask, step="post", alpha=.30,
                                   transform=clock.get_xaxis_transform(), color=color, label=label)
        for key, label, color in events:
            for number, instant in enumerate(time[data(key)]):
                clock.axvline(instant, color=color, linewidth=1, label=label if number == 0 else None)
        clock.legend(frameon=False, loc="upper left", fontsize=8)
        phases = data("reference_task_phase")
        transitions = np.flatnonzero(np.r_[True, phases[1:] != phases[:-1], True])
        for color_id, (start, stop) in enumerate(zip(transitions[:-1], transitions[1:], strict=True)):
            left, right = time[start], time[stop-1] + float(trace["dt"])
            stage.axvspan(left, right, color=("#d5e4f2", "#e8ecef")[color_id % 2])
            if right - left >= .075 * time[-1]:
                stage.text((left + right) / 2, .5, phases[start], ha="center", va="center", fontsize=7)
        target = data("target_ball_id")
        stage.set_title("Target ball ID " + ", ".join(str(x) for x in np.unique(target)), fontsize=9, loc="left")
        stage.set_ylim(0., 1.)
        stage.set_yticks([])
        aim.plot(time, np.rad2deg(data("base_yaw_rad")), label="Actual yaw", color="#334e68")
        aim.plot(time, np.rad2deg(data("reference_base_yaw_rad")), "--", label="Reference yaw", color="#334e68")
        aim.plot(time, np.rad2deg(data("basket_heading_error_rad")), label="Basket error", color="#b65c27", alpha=.8)
        aim.axhspan(-tolerance_deg, tolerance_deg, color="#b65c27", alpha=.10)
        aim.legend(frameon=False, loc="best", fontsize=8)
        distance.plot(time, data("tcp_ball_distance_m"), color="#994125")
        contacts.step(time, data("finger_contact").sum(-1), where="post", color="#3b7384")
        contacts.set_yticks([0, 1, 2])
        contacts.set_ylim(-.1, 2.1)
        contacts.set_xlabel("Physical time [s]")
        clock.set_title(f"{row['ball_count']} ball(s) · seed {row['seed']}")
        for axis in (clock, aim, distance, contacts):
            axis.grid(axis="y", color="#e6ebee")
        chosen.append(dict(seed=row["seed"], reference=row["reference"], termination=row["termination"],
                           grasp_wait_entry_s=time[data("grasp_wait_entry")].tolist(),
                           episode_seconds=float(time[-1]), min_tcp_ball_m=row["min_tcp_ball_m"]))
    for axis, label in zip(axes[:, 0], ("Reference frame", "Reference phase", "Yaw [°]", "TCP–ball [m]", "Finger contacts"),
                           strict=True):
        axis.set_ylabel(label)
    fig.suptitle("M1 240-minute Teacher · fixed scenes with hold assistance enabled")
    fig.savefig(output, dpi=140)
    plt.close(fig)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evaluation-dir", "output-dir", "zero-trace", "geometry", "turns", "historical-results"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    work, output = args.evaluation_dir, args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    geometry = read_json(args.geometry)["scene"]
    history = args.historical_results
    assisted_history = read_json(history / "evaluation_assisted.json")
    baseline = read_json(output / "zero_residual_evaluation.json")
    fixed_ids = scene_ids(baseline)
    old = {
        "483": {"fixed": read_json(work / "483_fixed.json")},
        "513": {"fixed": read_json(history / "evaluation_intermediate.json")},
        "575": {"fixed": read_json(history / "evaluation_after.json")},
    }
    for key, name in zip(old, ("baseline", "intermediate", "final"), strict=True):
        old[key]["assisted"] = assisted_history[name]
    fixed = dict(zero=dict(fixed=summarize(baseline)))
    for label, evaluations in old.items():
        for variant, evaluation in evaluations.items():
            assert scene_ids(evaluation) == fixed_ids and evaluation["max_steps"] == 14000
            fixed.setdefault(label, {})[variant] = summarize(evaluation)
    result = dict(fixed=fixed, random={})
    for label in ("030min", "060min", "120min", "180min", "final", "random"):
        bank_name = "random" if label == "random" else "fixed"
        for variant in ("fixed", "assisted"):
            eval_path = work / f"{label}_{variant}.json"
            evaluation = read_json(eval_path)
            assert evaluation["initial_frame"] == 0 and evaluation["max_steps"] == 14000
            assert evaluation["assist_hold"] == (variant == "assisted")
            if bank_name == "fixed":
                assert scene_ids(evaluation) == fixed_ids
                destination = fixed.setdefault(label, {})
            else:
                assert len(evaluation["episodes"]) == 40
                assert {key for key, _, _ in scene_ids(evaluation)}.isdisjoint(key for key, _, _ in fixed_ids)
                destination = result["random"]
            destination[variant] = summarize(evaluation)
            with np.load(eval_path.with_suffix(".npz"), allow_pickle=False) as trace:
                destination[variant]["physical_diagnostics"] = trace_metrics(trace, geometry)
                if label == "final" and variant == "assisted":
                    cases = evaluation["episodes"]
                    nearest = min(cases, key=lambda row: row["min_tcp_ball_m"])
                    multi = min((row for row in cases if row["ball_count"] == 4 and row is not nearest),
                                key=lambda row: row["min_tcp_ball_m"])
                    result["clock_examples"] = plot_clock(trace, (nearest, multi), output / "grasp_clock.png", 20.)
    assert scene_ids(read_json(work / "random_fixed.json")) == scene_ids(read_json(work / "random_assisted.json"))
    for label in ("final", "random"):
        with np.load(work / f"{label}_fixed.npz") as a, np.load(work / f"{label}_assisted.npz") as b:
            result[f"{label}_assist_state_equal"] = all(np.array_equal(a[key], b[key]) for key in
                ("tracking_state", "reference_frame", "tracking_alive", "finger_contact", "end_reason"))
    with np.load(args.zero_trace) as zero, np.load(work / "final_fixed.npz") as trained:
        turns = compare_wheels(zero, trained, read_json(args.turns), output)
        posture = compare_posture(zero, trained, late_wait_start=225)
        fixed["zero"]["fixed"]["physical_diagnostics"] = trace_metrics(zero, geometry)
    write_json(output / "turning_metrics.json", turns)
    write_json(output / "grasp_posture.json", posture)
    write_json(output / "evaluation_comparison.json", result)


if __name__ == "__main__":
    main()
