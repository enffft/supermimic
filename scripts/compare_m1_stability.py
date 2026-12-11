#!/usr/bin/env python3
"""Aggregate physically sensed support and wheel lateral speed in paired M1 traces."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_m1_grasp_posture import close_steps, compare, load

from supermimic.sugarv2.dynamic_policy_trace import slip_statistics

WHEELS = ("FAR", "FBL", "RAR", "RBL")


def phase_slip(trace, mask):
    lateral = trace["wheel_lateral_slip_m_s"]
    contact = trace["wheel_ground_contact"][mask]
    speed = lateral[mask]
    return dict(frames=int(mask.sum()), all_wheels=slip_statistics(speed), ground=slip_statistics(speed, contact),
                ground_contact_rate=float(contact.mean()) if contact.size else None,
                all_four_contact_rate=float(contact.all(-1).mean()) if contact.size else None,
                by_ground_wheel={name: slip_statistics(speed[:, i], contact[:, i]) for i, name in enumerate(WHEELS)})


def evaluate_slip(trace, turns):
    alive = trace["tracking_alive"]
    phase = trace["tracking_events"]
    frame = trace["reference_frame"]
    target = trace["reference_heading_velocity"]
    turn = np.zeros_like(alive)
    turn_results = {}
    for row in turns:
        col = trace["reference_ids"].tolist().index(row["reference"])
        turn[:, col] = (frame[:, col] >= row["start_frame"]) & (frame[:, col] < row["stop_frame"])
        individual = np.zeros_like(alive)
        individual[:, col] = turn[:, col]
        turn_results[str(row["seed"])] = phase_slip(trace, alive & individual)
    # Use planar reference vx and contact plan to identify straight rolling frames.
    straight = ((target[..., 0] >= .12) & (np.abs(target[..., 1]) <= .06) & (np.abs(target[..., 2]) <= .10)
                & (trace["reference_wheel_contact_planned"] == 1).all(-1))
    closure = (phase[..., 0] <= frame) & (frame <= phase[..., 1])
    close = close_steps(trace)
    offset = np.arange(len(alive))[:, None] - close
    first_second = (close >= 0) & (offset > 0) & (offset <= 50)
    result = {label: phase_slip(trace, alive & mask) for label, mask in (
        ("full", alive), ("fixed_turns", turn), ("straight_rolling", straight),
        ("closing_or_grasp_wait", closure), ("first_second_after_close", first_second))}
    if (alive & straight).any():
        vx = (trace["base_heading_velocity"] - target)[alive & straight, 0]
        result["straight_rolling"]["vx_rmse_m_s"] = float(np.sqrt((vx**2).mean()))
    result["fixed_turns_by_seed"] = turn_results
    contact = trace["wheel_ground_contact"][alive]
    weights = trace["wheel_soft_contact_weight"][alive]
    result["contact_calibration"] = dict(
        mean_soft_on_ground=float(weights[contact].mean()) if contact.any() else None,
        mean_soft_off_ground=float(weights[~contact].mean()) if (~contact).any() else None,
        binary_agreement_at_half=float(((weights >= .5) == contact).mean()),
        on_ground=phase_slip(trace, alive)["ground"]["samples"], off_ground=int((~contact).sum()))
    return result


def interaction_summary(evaluation, trace):
    rows = evaluation["episodes"]
    n = len(rows)
    alive = trace["tracking_alive"]
    resume = alive & trace["grasp_wait_resume"]
    duration = trace["grasp_wait_duration_steps"] * .02
    recovery = duration[resume]
    ended = duration[alive & (duration > 0)]
    return dict(iteration=evaluation["iteration"], scenes=n, assist_hold=evaluation["assist_hold"],
                grasp_freeze_disabled=evaluation.get("grasp_freeze_disabled", False),
                tracking=evaluation["tracking"], terminations={reason: sum(x["termination"] == reason for x in rows)
                                                               for reason in sorted({x["termination"] for x in rows})},
                **{k: sum(bool(r[v]) for r in rows) for k, v in (
                    ("bilateral_contact_scenes", "bilateral_contact_steps"),
                    ("clock_recovered_scenes", "grasp_wait_contact_successes"), ("timeouts", "grasp_wait_timeouts"),
                    ("grasp_scenes", "grasps"), ("placement_scenes", "placements"), ("fall_scenes", "falls"))},
                wait_duration_mean_s=float(ended.mean()) if ended.size else None,
                successful_wait_durations_s=recovery.tolist(),
                scenes_recovering_within_3_s=int((resume & (duration <= 3.)).any(0).sum()),
                scenes_recovering_within_5_s=int((resume & (duration <= 5.)).any(0).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "before-evaluation", "after-evaluation", "turns", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--late-wait-start", type=int, default=225)
    args = parser.parse_args()
    traces = load(args.before), load(args.after)
    np.testing.assert_array_equal(traces[0]["reference_ids"], traces[1]["reference_ids"])
    turns = json.loads(args.turns.read_text())
    evals = [json.loads(p.read_text()) for p in (args.before_evaluation, args.after_evaluation)]
    assert evals[0]["assist_hold"] == evals[1]["assist_hold"]
    result = dict(before=interaction_summary(evals[0], traces[0]), after=interaction_summary(evals[1], traces[1]),
                  posture=compare(*traces, late_wait_start=args.late_wait_start),
                  slip=dict(zip(("before", "after"), (evaluate_slip(t, turns) for t in traces), strict=True)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
