"""Check wheel speed signs and body-speed coupling in a saved tracking trace."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="representative_traces.npz")
    parser.add_argument("--metadata", type=Path, required=True, help="representative_traces.json")
    parser.add_argument("--case", default="vx_+0.300")
    parser.add_argument("--discard-seconds", type=float, default=2.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    metadata = json.loads(args.metadata.read_text())[args.case]
    widths = metadata["fields"]
    slices = {}
    offset = 0
    for name, width in widths.items():
        slices[name] = slice(offset, offset + width)
        offset += width

    trace = np.load(args.raw)[args.case]
    if trace.ndim != 2 or trace.shape[1] != offset:
        raise ValueError(f"Unexpected trace shape {trace.shape}; expected [T, {offset}]")
    dt = float(metadata["control_dt_s"])
    start = int(round(args.discard_seconds / dt))
    if start >= len(trace):
        raise ValueError("Discard interval removes the complete trace")
    trace = trace[start:]
    command = trace[:, slices["command"]]
    velocity = trace[:, slices["velocity_body"]][:, 0]
    wheel_velocity = trace[:, slices["wheel_velocity"]]
    wheel_target = trace[:, slices["wheel_velocity_target"]]
    wheel_contact = trace[:, slices["wheel_contact"]]
    radius = 0.086

    candidates = {}
    for sign in (-1.0, 1.0):
        equivalent = radius * sign * wheel_velocity
        error = equivalent - velocity[:, None]
        candidates[str(int(sign))] = {
            "rmse_to_body_by_wheel_m_s": np.sqrt(np.mean(error**2, axis=0)).tolist(),
            "correlation_to_body_by_wheel": [
                float(np.corrcoef(equivalent[:, i], velocity)[0, 1]) for i in range(4)
            ],
        }
    result = {
        "case": args.case,
        "discard_seconds": args.discard_seconds,
        "samples": int(len(trace)),
        "window_seconds": float(len(trace) * dt),
        "command_vx_m_s": float(np.mean(command[:, 0])),
        "body_vx_mean_m_s": float(np.mean(velocity)),
        "wheel_radius_m": radius,
        "theoretical_wheel_speed_rad_s": float(np.mean(command[:, 0]) / radius),
        "wheel_velocity_mean_rad_s_by_wheel": np.mean(wheel_velocity, axis=0).tolist(),
        "wheel_target_mean_rad_s_by_wheel": np.mean(wheel_target, axis=0).tolist(),
        "wheel_contact_fraction_by_wheel": np.mean(wheel_contact, axis=0).tolist(),
        "positive_joint_axis": candidates["1"],
        "negative_joint_axis": candidates["-1"],
        "recommended_joint_velocity_signs": [1.0, 1.0, 1.0, 1.0],
        "trace_sha256": hashlib.sha256(args.raw.read_bytes()).hexdigest(),
    }
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
