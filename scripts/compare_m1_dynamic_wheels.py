#!/usr/bin/env python3
"""Compare post-step wheel trajectories in fixed M1 turn windows."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

WHEELS = ("FAR", "FBL", "RAR", "RBL")
SIGNALS = ("tracking_state", "reference_state", "wheel_position_base_m", "reference_wheel_position_base_m",
           "wheel_clearance_m", "reference_wheel_clearance_m", "wheel_ground_contact", "reference_wheel_contact_planned",
           "base_yaw_rad", "reference_base_yaw_rad", "base_yaw_rate_rad_s", "reference_base_yaw_rate_rad_s")


def turn_samples(trace, reference, frames):
    col = trace["reference_ids"].tolist().index(reference)
    indices = trace["tracking_alive"][:, col].nonzero()[0]
    recorded = trace["reference_frame"][indices, col]
    positions = recorded.searchsorted(frames)
    valid = (positions < len(recorded)) & (recorded[np.minimum(positions, len(recorded) - 1)] == frames)
    samples = {key: trace[key][indices[positions[valid]], col] for key in SIGNALS}
    return samples, valid


def contact_switches(actual, planned, frames):
    result = []
    for wheel, sensed, reference in zip(WHEELS, actual.T, planned.T, strict=True):
        sensed, reference = sensed.astype(int), reference.astype(int)
        valid = (reference[:-1] >= 0) & (reference[1:] >= 0) & (np.diff(frames) == 1)
        total_expected = total_actual = 0
        offsets = []
        for edge in (-1, 1):
            expected = frames[1:][valid & (np.diff(reference) == edge)]
            available = frames[1:][valid & (np.diff(sensed) == edge)].tolist()
            total_expected += len(expected)
            total_actual += len(available)
            for frame in expected:
                if available:
                    closest = min(available, key=lambda candidate: abs(candidate - frame))
                    if abs(closest - frame) <= 5:
                        offsets.append(int(closest - frame))
                        available.remove(closest)
        result.append(dict(wheel=wheel, reference_switches=total_expected, actual_switches=total_actual,
                           matched_within_5_frames=len(offsets), matched_offsets_frames=offsets))
    return result


def summarize(samples, frames):
    height = samples["wheel_clearance_m"]
    target = samples["reference_wheel_clearance_m"]
    actual_contact = samples["wheel_ground_contact"]
    planned = samples["reference_wheel_contact_planned"]
    yaw = samples["base_yaw_rad"] - samples["reference_base_yaw_rad"]
    yaw = np.arctan2(np.sin(yaw), np.cos(yaw))
    yaw_rate = samples["base_yaw_rate_rad_s"] - samples["reference_base_yaw_rate_rad_s"]
    xy = samples["tracking_state"][:, :2] - samples["reference_state"][:, :2]
    wheel = samples["wheel_position_base_m"] - samples["reference_wheel_position_base_m"]
    valid = planned >= 0
    return dict(height_rmse_m=float(np.sqrt(((height - target)**2).mean())),
                height_rmse_m_by_wheel=np.sqrt(((height - target)**2).mean(0)).tolist(),
                peak_height_m=height.max(0).tolist(), reference_peak_height_m=target.max(0).tolist(),
                peak_height_error_m=(height.max(0) - target.max(0)).tolist(),
                wheel_position_rmse_m=float(np.sqrt((wheel**2).sum(-1).mean())),
                wheel_position_rmse_m_by_wheel=np.sqrt((wheel**2).sum(-1).mean(0)).tolist(),
                base_xy_rmse_m=float(np.sqrt((xy**2).sum(-1).mean())), base_yaw_rmse_rad=float(np.sqrt((yaw**2).mean())),
                base_yaw_rate_rmse_rad_s=float(np.sqrt((yaw_rate**2).mean())),
                contact_frame_agreement=float((actual_contact[valid] == planned[valid]).mean()) if valid.any() else None,
                actual_air_fraction=(~actual_contact).mean(0).tolist(),
                contact_switches=contact_switches(actual_contact, planned, frames))


def compare(before, after, turns, output):
    if (not np.array_equal(before["reference_ids"], after["reference_ids"]) or before["dt"] != after["dt"]
            or before["initial_frame"] != after["initial_frame"]):
        raise ValueError("Expected identical held-out reference order, timestep and initialization")
    dt = float(before["dt"])
    fig, axes = plt.subplots(len(WHEELS), len(turns), figsize=(4.2 * len(turns), 8.3), squeeze=False,
                             sharex="col", sharey=True, layout="constrained")
    rows = []
    for col, turn in enumerate(turns):
        frames = np.arange(turn["start_frame"], turn["stop_frame"])
        a, a_valid = turn_samples(before, turn["reference"], frames)
        b, b_valid = turn_samples(after, turn["reference"], frames)
        common = a_valid & b_valid
        for key in ("reference_wheel_clearance_m", "reference_wheel_contact_planned", "reference_state"):
            left, right = a[key][common[a_valid]], b[key][common[b_valid]]
            if key == "reference_state":
                # The final three columns are the policy's versioned velocity command.
                left, right = left[..., :-3], right[..., :-3]
            np.testing.assert_array_equal(left, right)
        row = dict(**turn, paired_frames=int(common.sum()), before_frames=int(a_valid.sum()), after_frames=int(b_valid.sum()))
        if common.any():
            row["before"] = summarize({key: vec[common[a_valid]] for key, vec in a.items()}, frames[common])
            row["after"] = summarize({key: vec[common[b_valid]] for key, vec in b.items()}, frames[common])
        rows.append(row)
        for wheel, ax in enumerate(axes[:, col]):
            ax.axhline(0., color="#cbd0d7", linewidth=.7)
            ax.plot(frames[a_valid] * dt, a["reference_wheel_clearance_m"][:, wheel] * 100.,
                    color="#282c34", linestyle="--", linewidth=1.4, label="Reference")
            ax.plot(frames[a_valid] * dt, a["wheel_clearance_m"][:, wheel] * 100.,
                    color="#b14b14", linewidth=1.1, label="Before")
            ax.plot(frames[b_valid] * dt, b["wheel_clearance_m"][:, wheel] * 100.,
                    color="#155c9b", linewidth=1.1, label="After")
            ax.grid(axis="y", color="#ebedf0", linewidth=.6)
            if col == 0:
                ax.set_ylabel(f"{WHEELS[wheel]} [cm]")
        axes[0, col].set_title(f"{turn['ball_count']} ball · seed {turn['seed']}")
        axes[-1, col].set_xlabel("Reference time [s]")
    fig.suptitle("Wheel clearance during held-out turns")
    axes[0, 0].legend(loc="best", fontsize="small", frameon=False)
    fig.savefig(output / "wheel_clearance_turns.png", dpi=150)
    plt.close(fig)
    return dict(wheel_order=WHEELS, comparison="Same reference frames reached by both policies", dt=dt, turns=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--after", required=True, type=Path)
    parser.add_argument("--turns", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    turns = json.loads(args.turns.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.before, allow_pickle=False) as before, np.load(args.after, allow_pickle=False) as after:
        result = compare(before, after, turns, args.output_dir)
    (args.output_dir / "turning_metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
