#!/usr/bin/env python3
"""Export auditable metrics from the frozen training artifacts and diagnostic replays."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from audit_m1_dual_regression_wm import context, load_trace, phase_masks, write_csv
from scipy.stats import spearmanr

from supermimic.kinematics.rotations import heading_yaw
from supermimic.sugarv2.ball_teacher import regularize
from supermimic.sugarv2.dynamic_control import roll_pitch
from supermimic.sugarv2.dynamic_execution import TORQUE_JOINT_NAMES
from supermimic.sugarv2.dynamic_reference import (
    BALL,
    CONTACT,
    GRASP_END,
    IMPACT,
    JOINTS,
    QD,
    REF_BALL,
    REF_TCP,
    TASK,
    TCP,
    TOOL,
    VELOCITIES,
    Q,
    soft_fall,
)

TRACE_CASES = ("A", "B", "early07", "C15", "D15", "C90", "D90")
MARKS = (
    "grasp_start_minus_1s",
    "grasp_start",
    "grasp_end",
    "grasp_end_plus_0.5s",
    "grasp_end_plus_1s",
)


def read(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def timeline(root, dest, output):
    progress = [
        json.loads(line) for line in (root / "train/progress.jsonl").read_text().splitlines()
    ]
    previous = {}
    scores = read(dest / "torque_holdout.json")
    rows = []
    for snap in progress:
        stage = snap["timed_stages"]
        aggregate = {
            key: sum(x[key] for x in snap["ball_counts"].values())
            for key in (
                "steps",
                "episodes",
                "grasps",
                "hold_2s",
                "placements",
                "successes",
                "switches",
                "falls",
            )
        }
        event_counts = {
            f"block_{key}": value - previous.get(key, 0) for key, value in aggregate.items()
        }
        fields = {
            key: value
            for key, value in snap.items()
            if isinstance(value, (int, float, bool))
            and (
                key.startswith(("reward", "predicted_feedforward", "critic_", "exploration_"))
                or key.endswith(("_grad", "_saturation_rate", "_weight_delta"))
                or key
                in (
                    "model_loss",
                    "imagined_return",
                    "bilateral_contact_episodes",
                    "physical_drop_episodes",
                    "grasp_wait_entries",
                    "grasp_wait_timeouts",
                    "grasp_wait_released_then_lift_successes",
                    "resets",
                )
            )
        }
        rows.append(
            dict(
                iteration=snap["iteration"],
                phase=snap["phase"],
                total_s=snap["elapsed_s"],
                rl_s=stage["rl_s"],
                **fields,
                **event_counts,
                contact_frame_lower_bound=snap["reward_bilateral_contact"] / 3.0,
            )
        )
        previous = aggregate
    write_csv(output / "training_timeline.csv", rows)
    checkpoint_rows = []
    files = [root / "train" / f"{name}.pt" for name in scores]
    for file in files:
        saved = torch.load(file, map_location="meta", mmap=True, weights_only=True)
        stage = saved["timed_stages"]
        checkpoint_rows.append(
            {
                "checkpoint": file.name,
                "iteration": saved["iteration"],
                "steps": saved["steps"],
                "rl_s": stage["rl_s"],
                "warmup_s": stage["warmup_s"],
                "validation_torque_mse": scores[file.stem],
            }
        )
    write_csv(
        output / "checkpoint_torque_holdout.csv",
        sorted(checkpoint_rows, key=lambda row: (row["steps"], row["rl_s"])),
    )
    return progress


def replays(dest, output):
    rows = []
    identity = None
    for path in sorted(dest.glob("*.json")):
        data = read(path)
        if "episodes" not in data:
            continue
        assert data["assist_hold"] and data["initial_frame"] == 0 and data["max_steps"] == 11100
        same = [(r["reference"], r["seed"], r["ball_count"]) for r in data["episodes"]]
        if identity is None:
            identity = same
        assert len(same) == 20 and same == identity
        for episode in data["episodes"]:
            row = {
                k: value
                for k, value in episode.items()
                if isinstance(value, (str, int, float, bool))
            }
            rows.append(dict(case=path.stem, **row))
    write_csv(output / "paired_episodes.csv", rows)


def state_pose(s):
    q = torch.from_numpy(s[3:7])
    return np.r_[s[:3], roll_pitch(q).numpy(), heading_yaw(q).numpy()].tolist()


def keyframes(trace, label, indexes):
    frame, live = trace["control_frame"], trace["tracking_alive"]
    rows = []
    for col in indexes:
        first = live[:, col] & (trace["control_task"][:, col] == 0)
        physical_frames = np.arange(len(live))
        start, end = trace["tracking_events"][0, col, [IMPACT, GRASP_END]]
        end_candidates = np.flatnonzero(first & (frame[:, col] == end))
        end_start = int(end_candidates[0]) if len(end_candidates) else len(live)
        requests = (
            first & (frame[:, col] == start - 50),
            first & (frame[:, col] == start),
            first & (frame[:, col] == end),
            first & (physical_frames == end_start + 25),
            first & (physical_frames == end_start + 50),
        )
        for name, hit in zip(MARKS, requests, strict=True):
            row = {"case": label, "ref": str(trace["reference_ids"][col]), "event": name}
            hits = np.flatnonzero(hit)
            if not len(hits):
                rows.append(row | {"available": False})
                continue
            t = int(hits[0])
            # Command at control_frame[t], resulting state and reference at reference_frame[t].
            actual, ref = trace["tracking_state"][t, col], trace["reference_state"][t, col]
            tool_dot = np.dot(actual[TOOL], ref[REF_TCP.start + 3 : REF_TCP.stop])
            grab_error = actual[TCP] - actual[BALL]
            row.update(
                available=True,
                control_frame=int(frame[t, col]),
                reward_frame=int(trace["reference_frame"][t, col]),
                command_frame=int(trace["command_frame"][t, col]),
                physical_s=float(trace["physical_time_s"][t]),
                actual_base_xyz_rpy=state_pose(actual),
                reference_base_xyz_rpy=state_pose(ref),
                actual_tcp_m=actual[TCP].tolist(),
                reference_tcp_m=ref[REF_TCP][:3].tolist(),
                ball_m=actual[BALL].tolist(),
                tcp_minus_ball_m=grab_error.tolist(),
                tcp_ball_distance_m=float(np.linalg.norm(grab_error)),
                tcp_reference_distance_m=float(np.linalg.norm(actual[TCP] - ref[REF_TCP][:3])),
                tcp_orientation_error_deg=float(
                    np.degrees(2 * np.arccos(np.clip(abs(tool_dot), 0.0, 1.0)))
                ),
                wheels_actual_base_m=trace["wheel_position_base_m"][t, col].tolist(),
                wheels_reference_base_m=trace["reference_wheel_position_base_m"][t, col].tolist(),
                jaw_raw_ref_m=float(trace["jaw_raw_reference_m"][t, col]),
                jaw_preloaded_m=float(trace["base23"][t, col, 22]),
                jaw_residual_m=float(trace["residual23"][t, col, 22]),
                jaw_command_m=float(trace["jaw_command_m"][t, col]),
                jaw_actual_m=float(trace["jaw_actual_m"][t, col]),
                finger_contact=trace["finger_contact"][t, col].tolist(),
                finger_normal_n=trace["finger_normal_n"][t, col].tolist(),
                torque_exec_nm=trace["exec41"][t, col, 23:].tolist(),
                residual23_si=trace["residual23"][t, col].tolist(),
                motor23=trace["motor23"][t, col].tolist(),
            )
            rows.append(row)
    return rows


def reward_parts(bank, trace, cfg, t, c, old_scale):
    def tensor(key):
        return torch.from_numpy(trace[key][t, c])

    state, frame = tensor("tracking_state"), tensor("reference_frame")
    clip, gate = tensor("control_reference"), tensor("reward_gate")
    ref = bank.at(clip, frame, stationary=tensor("stationary"))
    q = (state[:, Q][:, bank.positions] - ref[:, JOINTS][:, bank.positions]) / bank.q_scale[
        bank.positions
    ]
    tcp = (state[:, TCP] - ref[:, REF_TCP][:, :3]).square().sum(-1)
    wheel = state[:, QD][:, bank.wheels] - ref[:, VELOCITIES][:, bank.wheels]
    ball = (state[:, BALL] - ref[:, REF_BALL]).square().sum(-1)
    near, before = bank.events[clip, gate[:, TASK]][:, [0, 3]].T
    active = frame >= near - 50
    before = frame < before
    jaw = (state[:, Q.stop - 2 : Q.stop] - ref[:, JOINTS.stop - 2 : JOINTS.stop]) / 0.025
    fall, grasp, _, placed, _ = tensor("events").unbind(-1)
    terms = {}
    for prefix, names, data in (
        ("root_", ("xy", "height", "tilt", "yaw", "slip", "wait"), tensor("stability_reward")),
        (
            "interaction_",
            ("linear", "yaw_rate", "relative", "alignment", "contact"),
            tensor("interaction_reward")[:, :5],
        ),
    ):
        terms.update({prefix + name: values for name, values in zip(names, data.T, strict=True)})
    terms.update(
        joints=0.5 * torch.exp(-q.square().mean(-1) / 0.32**2),
        tcp=1.2 * torch.exp(-tcp / 0.09**2),
        wheel_speed=0.35 * torch.exp(-wheel.square().mean(-1) / 3.0**2),
        wheel_position=tensor("wheel_reward"),
        ball=1.6 * active * (0.7 + 0.3 * before) * torch.exp(-ball / 0.09**2),
        grasp=3.0 * grasp,
        placed=10.0 * placed,
        fall=-7.0 * fall,
        jaw=cfg.reward.jaw_tracking_weight / (1 + jaw.square().mean(-1)),
        action_regularization=-regularize(tensor("motor23"), tensor("last_motor23")),
    )
    reward = tensor("reward")
    torch.testing.assert_close(sum(terms.values()), reward, atol=8e-6, rtol=1e-6)
    old_q = (state[:, Q] - ref[:, JOINTS]) / old_scale
    old_q[:, bank.wheels] = 0
    quat = (state[:, 3:7] * ref[:, 3:7]).sum(-1).square().clamp_max(1.0)
    velocity = (state[:, 7:10] - ref[:, 7:10]).square().sum(-1)
    old_tracking = (
        torch.exp(-(state[:, :3] - ref[:, :3]).square().sum(-1) / 0.24**2)
        + 0.6 * torch.exp(-(1.0 - quat) / 0.045)
        + 0.5 * torch.exp(-old_q.square().mean(-1) / 0.32**2)
        + terms["tcp"]
        + 0.7 * torch.exp(-velocity / 0.2**2)
        + terms["wheel_speed"]
    )
    risk = soft_fall(
        state, bank.signature[1], cfg.learning.height_softness_m, cfg.learning.tilt_softness
    )
    return dict(
        current_total=reward,
        old_tracking_formula_on_current_trace=old_tracking,
        soft_fall_risk=risk,
        **terms,
    )


def traces(root, dest, output):
    bank, lane, cfg, _ = context(root, dest / "summary_scene.xml")
    historical = torch.load(
        "logs/m1_unilab_teacher_assisted_forty_minutes/training/teacher_best.pt",
        map_location="meta",
        weights_only=True,
        mmap=True,
    )
    old_scale = torch.tensor([*historical["metadata"]["motor_scales"], 0.025, 0.025])
    stamps, rewards, coverage, saturations = [], [], [], []
    try:
        for label in TRACE_CASES:
            trace = load_trace(dest / f"{label}.npz")
            stamps.extend(keyframes(trace, label, (0, 5, 10, 15)))
            live = trace["tracking_alive"] & (trace["control_task"] == 0)
            for name, unit, vals, sat in (
                ("action23", "rad_or_rad_s_or_m", trace["residual23"], trace["action_saturated"]),
                ("torque18", "N m", trace["exec41"][..., 23:], trace["torque_saturated"]),
            ):
                for j, (value, rate) in enumerate(
                    zip(np.sqrt(np.mean(vals[live] ** 2, 0)), sat[live].mean(0), strict=True)
                ):
                    axis = TORQUE_JOINT_NAMES[j] if name == "torque18" else str(j)
                    saturations.append(
                        {
                            "case": label,
                            "domain": name,
                            "axis": axis,
                            "unit": unit,
                            "rms": float(value),
                            "sat": float(rate),
                        }
                    )
            contacts0 = (trace["control_state"][..., CONTACT] > 0.5).all(-1)
            contacts1 = trace["finger_contact"].all(-1)
            for phase, mask in zip(
                ("approach", "turn", "descend", "close", "lift"), phase_masks(trace), strict=True
            ):
                select = live & mask
                t, c = np.nonzero(select)
                if not len(t):
                    continue
                pieces = reward_parts(bank, trace, cfg, t, c, old_scale)
                rewards.append(
                    dict(
                        case=label,
                        phase=phase,
                        steps=len(t),
                        **{key: float(val.mean()) for key, val in pieces.items()},
                    )
                )
                coverage.append(
                    {
                        "case": label,
                        "phase": phase,
                        "steps": len(t),
                        "bilateral": int((select & contacts1).sum()),
                        "bilateral_on": int((select & ~contacts0 & contacts1).sum()),
                        "bilateral_off": int((select & contacts0 & ~contacts1).sum()),
                        "grasp": int((select & trace["true_grasp"]).sum()),
                        "assist": int((select & trace["applied_eq_active"]).sum()),
                    }
                )
            coverage.append(
                {
                    "case": label,
                    "phase": "full_first_ball",
                    "steps": int(live.sum()),
                    "bilateral": int((live & contacts1).sum()),
                    "bilateral_on": int((live & ~contacts0 & contacts1).sum()),
                    "bilateral_off": int((live & contacts0 & ~contacts1).sum()),
                    "grasp": int((live & trace["true_grasp"]).sum()),
                    "assist": int((live & trace["applied_eq_active"]).sum()),
                    "hold_2s": int((live & trace["holding_2s"]).sum()),
                    "transport_frames": int(
                        (live & (trace["reference_task_phase"] == "TRANSPORT")).sum()
                    ),
                    "placed": int((live & trace["placed"]).sum()),
                }
            )
    finally:
        lane.close()
    json_file(output / "grasp_keyframes.json", stamps)
    write_csv(output / "replay_reward_components.csv", rewards)
    write_csv(output / "replay_contact_coverage.csv", coverage)
    write_csv(output / "replay_joint_commands.csv", saturations)


def probe_summary(dest, output):
    rows = read_csv(dest / "wm_action_response.csv")
    groups = {}
    for row in rows:
        if row["status"] == "ok" and row["gain"]:
            for group, amp in (("all", "both"), (row["case"], row["amplitude"])):
                key = (row["policy"], row["model"], row["horizon"], group, amp)
                groups.setdefault(key, []).append(row)
    compact = []
    for (policy, wm, h, case, amplitude), values in sorted(groups.items()):
        median = {
            key: float(np.median([float(r[key]) for r in values]))
            for key in (
                "gain",
                "cosine",
                "nominal_tcp_rmse_mm",
                "logger_tcp_error_mm",
                "real_joint_rad_or_m_s",
                "wm_joint_rad_or_m_s",
                "real_base_m_s",
                "wm_base_m_s",
                "real_tcp_mm",
                "wm_tcp_mm",
            )
        }
        changed = [r for r in values if int(r["real_contact_delta"])]
        compact.append(
            dict(
                policy=policy,
                model=wm,
                horizon=h,
                case=case,
                amplitude=amplitude,
                n=len(values),
                sign_rate=float(np.mean([int(r["sign"]) for r in values])),
                contact_flips=len(changed),
                contact_flip_direction_hits=sum(
                    int(r["real_contact_delta"]) == int(r["wm_contact_delta"]) for r in changed
                ),
                **median,
            )
        )
    write_csv(output / "wm_response_summary.csv", compact)
    value_rows = read_csv(dest / "critic_values.csv")
    summary = []
    for policy in dict.fromkeys(r["policy"] for r in value_rows):
        d = [r for r in value_rows if r["policy"] == policy]
        for on_hold, keep in (
            ("all", d),
            ("no_assist_engagement", [r for r in d if r["after_start_assisted"] == "False"]),
        ):
            if len(keep) < 3:
                continue
            for estimate, target in (
                ("critic", "real_discounted"),
                ("imagined_4_hard", "real_4"),
                ("wm_recorded_4", "real_4"),
                ("imagined_bootstrapped", "real_discounted"),
            ):
                x = np.array([float(r[estimate]) for r in keep])
                y = np.array([float(r[target]) for r in keep])
                result = spearmanr(x, y).statistic
                pearson = np.corrcoef(x, y)[0, 1]
                summary.append(
                    {
                        "policy": policy,
                        "scope": on_hold,
                        "n": len(keep),
                        "estimate": estimate,
                        "target": target,
                        "average_pred": float(x.mean()),
                        "average_real": float(y.mean()),
                        "mae": float(abs(x - y).mean()),
                        "rmse": float(np.sqrt(np.mean((x - y) ** 2))),
                        "spearman": float(result) if np.isfinite(result) else "",
                        "pearson": float(pearson) if np.isfinite(pearson) else "",
                    }
                )
    write_csv(output / "critic_value_summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    timeline(args.root, args.destination, args.output)
    replays(args.destination, args.output)
    traces(args.root, args.destination, args.output)
    probe_summary(args.destination, args.output)


if __name__ == "__main__":
    main()
