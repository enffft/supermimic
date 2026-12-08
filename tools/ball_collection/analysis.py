"""Comparable motion and contact statistics from saved 50 Hz references."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .quality_check import event_groups
from .scene import read_json, write_json
from .trajectories import derivative


def intervals(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def slip_metrics(values, mask, dt):
    slip = np.abs(values[mask])
    if not slip.size:
        return {}
    return {
        "samples": len(slip), "max_m_s": float(slip.max()), "mean_abs_m_s": float(slip.mean()),
        "rms_m_s": float(np.sqrt(np.mean(slip**2))), "p95_m_s": float(np.percentile(slip, 95)),
        "integral_all_wheels_m": float(slip.sum() * dt),
        "time_fraction_above_0_02": float(np.mean(slip > .02)),
    }


def analyze(clip, events):
    time = clip["time"]
    dt = float(time[1] - time[0])
    base = clip["base_pos"]
    yaw = clip["base_rpy"][:, 2]
    velocity = derivative(base, dt)
    yaw_rate = derivative(yaw, dt)
    speed = np.linalg.norm(velocity[:, :2], axis=1)
    lateral_speed = np.sum(velocity[:, :2] * np.c_[-np.sin(yaw), np.cos(yaw)], axis=1)
    turn = abs(yaw_rate) >= .02
    moving = speed >= .01
    lateral = abs(lateral_speed) >= .02
    phase = clip["task_phase"]
    contact = clip["contact_mask"]
    group = event_groups(events)
    stops = []
    reversals = []
    grabs = []
    for start, end in intervals(~moving & ~turn):
        reversal = (start > 0 and end < len(time)
                    and velocity[start - 1, :2] @ velocity[end, :2]
                    < -.8 * speed[start - 1] * speed[end])
        if reversal:
            reversals.append(float(time[(start + end - 1) // 2]))
        duration = float((time[end - 1] - time[start]) + (dt if end < len(time) else 0))
        if duration < .20 - 1e-9:
            continue
        center = (start + end - 1) // 2
        if start == 0:
            reason = "task_start"
        elif end == len(time):
            reason = "task_finish"
        elif any(start <= e["release"] < end for e in group.values() if "release" in e):
            reason = "precise_release"
        else:
            # Segment labels cannot establish that a stop was necessary.
            reason = "navigation_or_idle"
        stops.append({"start_s": float(time[start]), "duration_s": duration,
                      "end_s": float(time[start]) + duration,
                      "phase": str(phase[center]), "reason": reason, "direction_reversal": bool(reversal)})
    center_velocity = clip.get("grasp_center_velocity_world", clip["ee_velocity_world"])
    for ball, marks in group.items():
        if "grasp_end" not in marks:
            continue
        frame = marks["grasp_end"]
        lift = marks["lift_end"]
        end = marks.get("carry_ready", min(len(time) - 1, lift + round(2.76 / dt)))
        recovery = slice(frame, end + 1)
        gripping = slice(marks["descend_start"], frame + 1)
        moving_arm = np.linalg.norm(clip["arm_qd"][recovery], axis=1) > .05
        grabs.append({
            "ball_id": ball,
            "pick_s": float(time[lift] - time[marks.get("prepare", marks["pregrasp"])]),
            "place_s": float(time[marks["retract_end"]] - time[marks.get("place_start", marks["place_ready"] - round(2.36 / dt))])
                if "retract_end" in marks else None,
            "mean_grasp_speed_m_s": float(speed[gripping].mean()),
            "speed_before_grasp_m_s": float(speed[max(0, frame - round(.5 / dt))]),
            "speed_half_second_after_m_s": float(speed[min(len(time) - 1, frame + round(.5 / dt))]),
            "horizontal_tcp_peak_m_s": float(np.max(np.linalg.norm(center_velocity[gripping, :2], axis=1))),
            "moving_arm_and_base_fraction": float(np.mean(moving_arm & moving[recovery])),
            "accelerating_with_arm_fraction": float(np.mean(moving_arm & (derivative(speed, dt)[recovery] > .02))),
        })
    parts = {
        "straight": moving & ~turn & ~lateral, "turn": turn & ~moving, "lateral": lateral & ~turn,
        "combined": turn & moving, "grasp": np.isin(phase, ["VELOCITY_MATCH", "DESCEND", "GRASP"]),
        "transport": phase == "TRANSPORT",
    }
    velocities = {name: clip[name] for name in ("leg_qd", "wheel_qd", "arm_qd", "ee_velocity_world",
                                               "base_ang_vel")}
    velocities["base_lin_vel"] = velocity
    slips = clip["lateral_slip_residual"]
    counts = contact.sum(axis=1)
    return {
        "duration_s": float(time[-1] - time[0]), "frames": len(time), "dt": dt,
        "travel_distance_m": float(np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1).sum()),
        "rotation_total_rad": float(abs(np.diff(yaw)).sum()),
        "static_s": float(np.count_nonzero((~moving & ~turn)[:-1]) * dt),
        "translation_stop_s": float(np.count_nonzero(~moving[:-1]) * dt),
        "turn_s": float(np.count_nonzero(turn[:-1]) * dt),
        "in_place_turn_s": float(np.count_nonzero((turn & ~moving)[:-1]) * dt),
        "moving_turn_s": float(np.count_nonzero((turn & moving)[:-1]) * dt),
        "combined_motion_s": float(np.count_nonzero((turn & moving & lateral)[:-1]) * dt),
        "continuous_translation_ratio": float(moving[:-1].mean()),
        "mean_base_speed_m_s": float(speed[:-1].mean()),
        "direction_reversal_s": reversals, "direction_reversal_count": len(reversals),
        "low_progress_navigation_s": float(np.count_nonzero(
            (moving & (speed < .03) & ~turn & np.isin(phase, ["APPROACH", "TRANSPORT"]))[:-1]) * dt),
        "navigation_or_idle_stop_time_s": sum(s["duration_s"] for s in stops if s["reason"] == "navigation_or_idle"),
        "stop_intervals": stops, "navigation_or_idle_stops": sum(s["reason"] == "navigation_or_idle" for s in stops),
        "task_stops": sum(s["reason"] != "navigation_or_idle" for s in stops),
        "phase_time_s": {str(p): float(np.count_nonzero(phase[:-1] == p) * dt) for p in np.unique(phase)},
        "mean_transport_speed_m_s": float(speed[phase == "TRANSPORT"].mean()) if np.any(phase == "TRANSPORT") else None,
        "grasp": grabs, "slip": slip_metrics(slips, contact, dt),
        "slip_by_motion": {name: slip_metrics(slips, contact & select[:, None], dt)
                           for name, select in parts.items()},
        "turn_intervals": [{"start_s": float(time[start]), "end_s": float(time[end - 1]),
                            "slip": slip_metrics(slips[start:end], contact[start:end], dt)}
                           for start, end in intervals(turn)],
        "contact_switches": int(np.count_nonzero(np.diff(contact, axis=0))),
        "swing_count_per_leg": np.count_nonzero(contact[:-1] & ~contact[1:], axis=0).tolist(),
        "contact_fraction": float(contact.mean()), "swing_duty_per_leg": (~contact).mean(axis=0).tolist(),
        "min_contact_count": int(counts.min()),
        "support_margin_min_m": float(clip["support_margin"].min()),
        "support_margin_p05_m": float(np.percentile(clip["support_margin"], 5)),
        "negative_margin_s": float(np.count_nonzero((clip["support_margin"][:-1] < 0) & (counts[:-1] >= 3)) * dt),
        "diagonal_support_s": float(np.count_nonzero(counts[:-1] == 2) * dt),
        "diagonal_com_distance_max_m": float(np.max(-clip["support_margin"][counts == 2]))
            if np.any(counts == 2) else 0.,
        "velocities": {k: float(abs(v).max()) for k, v in velocities.items()},
        "accelerations": {k: float(abs(derivative(v, dt)).max()) for k, v in velocities.items()},
        "base_linear_jerk_peak_m_s3": float(abs(derivative(derivative(velocity, dt), dt)).max()),
    }


def write_analysis(clip, events, out, *, debug=True):
    result = analyze(clip, events)
    write_json(out / "analysis.json", result)
    write_json(out / "stop_events.json", result["stop_intervals"])
    if not debug:
        return result
    t, dt = clip["time"], result["dt"]
    velocities = derivative(clip["base_pos"], dt)
    yaw_rate = derivative(clip["base_rpy"][:, 2], dt)
    acceleration = derivative(velocities, dt)
    jerk = derivative(acceleration, dt)
    np.savetxt(out / "base_velocity.csv",
               np.c_[t, velocities, yaw_rate, np.linalg.norm(velocities[:, :2], axis=1), acceleration, jerk],
               delimiter=",", header="time_s,vx,vy,vz,yaw_rate,horizontal_speed,ax,ay,az,jerk_x,jerk_y,jerk_z",
               comments="", fmt="%.8g")
    with (out / "phase_timing.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["phase", "duration_s", "fraction"])
        writer.writerows((phase, seconds, seconds / result["duration_s"])
                         for phase, seconds in result["phase_time_s"].items())
    with (out / "contact_metrics.csv").open("w", newline="") as file:
        rows = {"all_support": result["slip"], **result["slip_by_motion"]}
        writer = csv.DictWriter(file, ["motion", *result["slip"]], lineterminator="\n")
        writer.writeheader()
        writer.writerows({"motion": name, **metrics} for name, metrics in rows.items() if metrics)
    return result


def write_contact_data(clip, out):
    axis = clip["wheel_axis_world"]
    rot = Rotation.from_quat(clip["base_quat"][:, [1, 2, 3, 0]]).as_matrix()
    points = clip["wheel_center_fk"]
    local = np.einsum("tij,tik->tjk", rot, (points - clip["base_pos"][:, None]).transpose(0, 2, 1))
    t = clip["time"]
    names = ("FAR", "FBL", "RAR", "RBL")
    header = ["time_s", "wheel", "phase", "clearance_m", "world_x", "world_y", "world_z",
              "body_x", "body_y", "body_z", "axis_x", "axis_y", "axis_z", "lateral_m_s", "rolling_m_s"]
    columns = np.column_stack([np.repeat(t, 4), np.tile(names, len(t)), clip["contact_phase"].ravel(),
                               clip["wheel_clearance"].ravel(), points.reshape(-1, 3),
                               local.transpose(0, 2, 1).reshape(-1, 3), axis.reshape(-1, 3),
                               clip["lateral_slip_residual"].ravel(), clip["rolling_residual"].ravel()])
    np.savetxt(out / "contact_schedule.csv", columns, header=",".join(header), fmt="%s", delimiter=",", comments="")
    np.savetxt(out / "support.csv", np.c_[t, clip["com_pos"], clip["support_margin"], clip["support_correction"]],
               header="time,com_x,com_y,com_z,margin,shift_x,shift_y,shift_z", delimiter=",", comments="", fmt="%.7g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    events = read_json(args.episode / "task_events.json")
    with np.load(args.episode / "episode.npz", allow_pickle=False) as clip:
        result = write_analysis(clip, events, args.output_dir)
    inputs = ["episode.npz", "scene.json", "config_snapshot.yaml", "grasp_template.json",
              "quality_summary.json", "task_events.json", "generation_timing.json", "manifest.json"]
    write_json(args.output_dir / "source_hashes.json", {
        name: hashlib.sha256((args.episode / name).read_bytes()).hexdigest()
        for name in inputs if (args.episode / name).is_file()})
    print(result["duration_s"], result["static_s"], result["slip"])


if __name__ == "__main__":
    main()
