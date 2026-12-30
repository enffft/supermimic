"""Aggregate matched stock MJLab trials for short checkpoint interventions."""

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

KINDS = ("forward_backward", "lateral", "yaw")
AXES = ("vx_m_s", "vy_m_s", "wz_rad_s")


def summarize(root):
    metadata = json.loads((root / "results.json").read_text())
    fixed = [
        row
        for row in metadata["metrics"]
        if row["segment"] == 0 and row["case"].startswith(("vx", "vy", "wz", "stand"))
    ]

    def mean(rows, key):
        values = [row[key] for row in rows if row[key] is not None]
        return statistics.fmean(values) if values else None

    groups = {}
    for axis, kind in zip(AXES, KINDS, strict=True):
        rows = [row for row in fixed if row["category"] == kind]
        keys = (
            "rmse_" + axis,
            "joint_rmse_rad",
            "joint_rate_rmse_rad_s",
            "alternations_hz",
            "contact_agreement",
            "axial_slip_m_s",
        )
        groups[kind] = {
            "cases": len({r["case"] for r in rows}),
            "trials": len(rows),
            "valid_steady": sum(r["rmse_" + axis] is not None for r in rows),
            **{key: mean(rows, key) for key in keys},
        }
    for case in ("vy-5", "vy-10", "vy+5", "vy+10", "wz+80", "stand"):
        rows = [row for row in fixed if row["case"] == case]
        groups[case] = {
            key: mean(rows, key)
            for key in (
                "mean_vy_m_s",
                "mean_wz_rad_s",
                "rmse_vy_m_s",
                "alternations_hz",
                "zero_speed_drift_m",
                "zero_speed_yaw_drift_rad",
            )
        }
    with np.load(root / "telemetry.npz") as data:
        expected = [sum(span for _, span in metadata["cases"][n]) for n in data["case_names"]]
        groups["early_episodes"] = int((data["ends"] < expected).sum())
        groups["episodes"] = len(data["ends"])
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    root = args.run / "diagnostics"
    paths = {
        "base_270": args.run / "evaluation/had_270",
        "base_300": args.run / "evaluation/had_300",
        "standard": root / "intervention/standard/stock",
        "detach_bootstrap": root / "intervention/detach_bootstrap/stock",
        "amplify_motion_grad": root / "intervention/amplify_motion_grad/stock",
    }
    comparison = {
        label: summarize(path) for label, path in paths.items() if (path / "results.json").exists()
    }
    for label, data in comparison.items():
        print(
            label,
            [
                (
                    kind,
                    round(data[kind]["rmse_" + axis], 4),
                    round(data[kind]["joint_rmse_rad"], 4),
                    round(data[kind]["alternations_hz"], 3),
                )
                for kind, axis in zip(KINDS, AXES)
            ],
            "early",
            data["early_episodes"],
            "vy-0.1",
            round(data["vy-10"]["mean_vy_m_s"], 4),
        )
    (root / "intervention_summary.json").write_text(
        json.dumps(comparison, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
