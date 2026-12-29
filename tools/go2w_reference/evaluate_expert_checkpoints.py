"""Sweep elapsed-time checkpoints and compare the best checkpoint with final and historical policies."""

import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess
import sys

from expert_bank_admission import sha256


EVALUATOR = Path(__file__).with_name("evaluate_reference_tracking.py")
AXES = ("vx", "vy", "wz")


def metrics(result):
    trials = result["trials"]
    fixed = [row for row in trials if row["mode"] == "fixed" and row["target"]]
    complete = [row for row in fixed if row["completion_ratio"] is not None and row.get("h32_velocity_rmse") is not None]
    axis_relative_error = []
    for axis, name in enumerate(AXES):
        values = [row["h32_velocity_rmse"][axis]/abs(row["target"]) for row in complete if row["axis"] == name]
        axis_relative_error.append(statistics.mean(values) if values else None)
    dynamic = [row for row in complete if row["axis"] in ("vy", "wz")]
    stationary_gait = sum(row["diagonal_alternations"] == 0 for row in dynamic)
    failures = sum(row["first_done_s"] is not None for row in trials)
    completion_error = statistics.mean(abs(row["completion_ratio"]-1.) for row in complete) if complete else None
    slip = [row["axial_support_slip_mean_m_s"] for row in complete if row["axial_support_slip_mean_m_s"] is not None]
    speed_error = statistics.mean(axis_relative_error) if all(v is not None for v in axis_relative_error) else None
    selection_score = (.45*completion_error + .45*speed_error + .10*stationary_gait/max(1, len(dynamic))) \
        if speed_error is not None else None
    return dict(failed_trials=failures, complete_dynamic_trials=len(dynamic), zero_alternation_trials=stationary_gait,
                vx_relative_h32_rmse=axis_relative_error[0], vy_relative_h32_rmse=axis_relative_error[1],
                wz_relative_h32_rmse=axis_relative_error[2], mean_absolute_completion_error=completion_error,
                mean_axial_slip_m_s=statistics.mean(slip) if slip else None, selection_score=selection_score)


def evaluate(args, checkpoint, name, phase):
    folder = args.output / name
    command = [sys.executable, "-u", str(EVALUATOR), "--reference", str(args.reference),
               "--motion-bank", str(args.bank), "--tracking-config", str(args.tracking_config),
               "--checkpoint", str(checkpoint), "--device", args.device, "--seed", str(args.seed),
               "--seconds", str(args.seconds), "--output", str(folder), "--case-set", f"expert-{phase}",
               "--repeats", str(args.repeats if phase == "full" else 1)]
    if phase == "quick":
        command.append("--metrics-only")
    with (args.output / f"{name}.log").open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    return json.loads((folder / "results.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("reference", "bank", "tracking-config", "checkpoints", "output"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--baseline", nargs=2, action="append", default=[], metavar=("LABEL", "CHECKPOINT"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--seconds", type=float, default=10.)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    manifest = json.loads((args.checkpoints / "checkpoint_manifest.json").read_text())
    checkpoints = sorted((row for row in manifest["checkpoints"] if "wall_clock" in row),
                         key=lambda row: row["global_iteration"])
    deadlines = [row["wall_clock"]["scheduled_seconds"] for row in checkpoints]
    if deadlines != [[second] for second in range(1800, 18001, 1800)] or not checkpoints[-1]["wall_clock"]["final"]:
        parser.error("The sweep expects ten verified 30-minute checkpoints ending at 5 hours")
    for row in checkpoints:
        if sha256(args.checkpoints / row["file"]) != row["sha256"]:
            parser.error("Checkpoint hash mismatch for " + row["file"])
    labels = [label for label, _ in args.baseline]
    if (len(labels) != len(set(labels)) or any(not label.replace("_", "").isalnum() for label in labels)
            or set(labels) & {"best", "final"}):
        parser.error("Baseline labels must be distinct alphanumeric names with optional underscores")
    args.output.mkdir(parents=True, exist_ok=False)
    sweep = []
    for row in checkpoints:
        checkpoint = args.checkpoints / row["file"]
        name = f"minute_{int(row['wall_clock']['scheduled_seconds'][0]/60):03d}"
        result = evaluate(args, checkpoint, name, "quick")
        sweep.append(dict(run=name, checkpoint=str(checkpoint), elapsed_seconds=row["wall_clock"]["elapsed_seconds"],
                          actor_optimizer_updates=row["actor_optimizer_updates"], **metrics(result)))
    finite = [row for row in sweep if row["selection_score"] is not None]
    best = min(finite or sweep, key=lambda row: (row["failed_trials"], row["selection_score"]
                                                if row["selection_score"] is not None else float("inf")))
    with (args.output / "checkpoint_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, sweep[0])
        writer.writeheader()
        writer.writerows(sweep)
    (args.output / "selected_checkpoints.json").write_text(json.dumps(
        {"best": best["checkpoint"], "final": sweep[-1]["checkpoint"]}, indent=2)+"\n")
    if best["checkpoint"] != sweep[-1]["checkpoint"]:
        evaluate(args, best["checkpoint"], "best", "full")
    evaluate(args, sweep[-1]["checkpoint"], "final", "full")
    for name, checkpoint in args.baseline:
        evaluate(args, checkpoint, name, "full")


if __name__ == "__main__":
    main()
