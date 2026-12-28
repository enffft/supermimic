"""Generate and compare an independent flat bank using measured MPC-WBC gait timing."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from . import ROOT
from .generate import generate_dataset
from .quality_check import load_clip, rms


def gait_metrics(contact, wheel_qd, leg_qd, lift, dt):
    bits = contact.astype(int) @ np.array([1, 2, 4, 8])
    # Ignore partial segments at the edges of the constant-command window.
    cuts = np.flatnonzero(np.diff(bits)) + 1
    lengths = np.diff(cuts)
    modes = bits[cuts[:-1]]
    stance = lengths[modes == 15]
    diagonal = lengths[np.isin(modes, (6, 9))]
    return dict(
        all_support_fraction=float((bits == 15).mean()),
        all_support_segment_s=float(np.median(stance) * dt) if len(stance) else None,
        diagonal_segment_s=float(np.median(diagonal) * dt) if len(diagonal) else None,
        peak_lift_mm=float(lift.max() * 1000.),
        support_wheel_rate_rms_rad_s=rms(wheel_qd[contact]),
        joint_rate_rms_rad_s=rms(leg_qd),
    )


def bank_rows(bank, name, motion_ids):
    manifest = json.loads((bank / "manifest.json").read_text())
    motions = {motion["motion_id"]: motion for motion in manifest["motions"]}
    missing = motion_ids - motions.keys()
    if missing:
        raise ValueError(f"{bank} is missing comparison motions: {sorted(missing)}")
    for motion_id in sorted(motion_ids):
        motion = motions[motion_id]
        clip = load_clip(bank / motion["file_path"])
        target = np.array(motion["nominal_command"])
        plateau = np.all(np.isclose(clip["command"], target, rtol=0., atol=1e-8), axis=1)
        contact = clip["contact_mask"][plateau]
        lift = clip["contact_point"][plateau, :, 2]
        if not plateau.any():
            raise ValueError(f"No constant-command frames for {motion['motion_id']}")
        metrics = gait_metrics(contact, clip["wheel_qd"][plateau], clip["leg_qd"][plateau],
                               lift, manifest["dt"])
        yield dict(source=name, motion=motion["motion_id"], vx=target[0], vy=target[1], wz=target[2],
                   quality=motion["quality_status"], reasons=" ".join(motion["failure_reasons"]),
                   candidate=str(motion["planning_parameters"]),
                   rolling_residual_rms_m_s=rms(clip["rolling_residual"][plateau][contact]),
                   lateral_residual_rms_m_s=rms(clip["lateral_residual"][plateau][contact]),
                   **metrics)


def rollout_row(run):
    protocol = json.loads((run / "protocol.json").read_text())
    if protocol.get("slope_deg", 0.) != 0. or protocol["termination"] != "completed":
        raise ValueError(f"Expected a completed flat rollout at {run}")
    start, end = protocol["steady_window_s"]
    with np.load(run / "rollout.npz") as data:
        window = (data["time"] >= start - 1e-8) & (data["time"] <= end + 1e-8)
        if window.sum() < round((end - start) / protocol["log_dt_s"]):
            raise ValueError(f"Incomplete constant-command window at {run}")
        metrics = gait_metrics(data["contact_mask"][window], data["wheel_qd"][window],
                               data["leg_qd"][window], data["lift"][window], protocol["log_dt_s"])
    vx, vy, wz = protocol["command"]
    return dict(source="mpc_wbc_physics", motion=run.name, vx=vx, vy=vy, wz=wz,
                quality=protocol["termination"], **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, default=ROOT / "data/go2w_motion_bank")
    parser.add_argument("--rollouts", type=Path, nargs="*", default=())
    args = parser.parse_args()
    config = yaml.safe_load(Path(__file__).with_name("full_flat_config.yaml").read_text())
    del config["command_ranges"]
    config["commands"] = dict(
        forward_backward=[-.20, .20],
        lateral=[-.20, -.10, -.05, -.02, .02, .05, .10, .20],
        yaw=[-.40, -.30, -.10, -.04, .04, .10, .30, .40],
    )
    planner = config["planner"]
    planner["brake_pure_yaw"] = True
    # Columns are swing time, height, landing preview, settle time and
    # correction blend. The discretized .20/.12 pair yields .18/.14 s.
    planner["diagonal_swing_candidates"][:0] = [
        [.20, .035, .20, .12, .18],
        [.26, .035, .20, .12, .18],
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    config_path = args.output / "pilot_config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    bank = args.output / "bank"
    generate_dataset(bank, config_path=config_path)
    manifest = json.loads((bank / "manifest.json").read_text())
    motion_ids = {row["motion_id"] for row in manifest["motions"]}
    rows = [
        *bank_rows(args.baseline, "historical_kinematic", motion_ids),
        *bank_rows(bank, "mpc_informed_kinematic", motion_ids),
        *(rollout_row(run) for run in args.rollouts),
    ]
    columns = dict.fromkeys(key for row in rows for key in row)
    with (args.output / "gait_comparison.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
