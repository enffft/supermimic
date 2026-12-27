#!/usr/bin/env python3
"""Summarize fixed-layout evaluations and plot mixed DAgger losses."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


DIAGONALS = np.array([[1, 0, 0, 1], [0, 1, 1, 0]], dtype=bool)
POLICIES = ("source", "best", "final")
LOSSES = tuple(f"{source}_{term}" for source in ("expert", "online")
               for term in ("action", "latent", "jaw"))


def gait_metrics(directory, rows):
    stats = Counter()
    for row in rows:
        with np.load(directory / f"{row['episode_id']:04d}.npz") as trace:
            with np.load(Path(row["path"]) / "episode.npz") as bank:
                planned = bank["contact_mask"][trace["control_frame"]].astype(bool)
            turn = np.abs(trace["command"][:, 2]) >= .20
            gait = turn & ~planned.all(-1)
            contact = trace["pre_wheel_contact"].astype(bool)[gait]
            airborne = ~contact & (trace["wheel_clearance"][gait] > .003)
            swing = ~planned[gait]
            diag = (contact[:, None, :] == DIAGONALS).all(-1)
            diag &= (airborne[:, None, :] | DIAGONALS).all(-1)
            stats.update(
                turn=int(turn.sum()), gait=int(gait.sum()), planned_swing=int(swing.sum()),
                airborne=int((airborne & swing).sum()), diagonals=int(diag.any(-1).sum()),
                all_contact=int(contact.all(-1).sum()),
                yaw_squared=float(np.square(trace["reference_errors"][turn, 1]).sum()),
            )
    return {
        "turn_steps": stats["turn"], "gait_steps": stats["gait"],
        "turn_yaw_rmse_deg": float(np.degrees(np.sqrt(stats["yaw_squared"] / stats["turn"])))
        if stats["turn"] else None,
        "diagonal_fraction": stats["diagonals"] / stats["gait"] if stats["gait"] else None,
        "four_contact_fraction": stats["all_contact"] / stats["gait"] if stats["gait"] else None,
        "swing_recall": stats["airborne"] / stats["planned_swing"] if stats["planned_swing"] else None,
    }


def validation_summary(directory, rows):
    targets = {}
    for task in range(4):
        eligible = [r for r in rows if r["ball_count"] > task]
        reached = [t for r in eligible for t in r["per_target"] if t["task"] == task]
        targets[str(task + 1)] = {
            "eligible": len(eligible), "reached": len(reached),
            **{key: sum(t[key] for t in reached) for key in ("assisted_capture", "lift", "placed")},
        }
    return {
        **{key: sum(r[key] for r in rows) for key in ("success", "placements", "falls", "drops")},
        "layouts": len(rows), "balls": sum(r["ball_count"] for r in rows),
        "targets": targets,
        "mean_scene_rmse": {
            key: float(np.mean([r["tracking"][key] for r in rows]))
            for key in ("base_xy_m", "base_yaw_rad", "tcp_m", "leg_rad", "arm_rad")
        },
        "end_reasons": dict(Counter(r["end_reason"] for r in rows)),
        "gait": gait_metrics(directory, rows),
    }


def training_statistics(root, rows):
    updates = [update for row in rows for update in row["losses"]]
    sampling = {(u["sampling"]["expert_sample_count"], u["sampling"]["online_sample_count"],
                 u["sampling"]["recent_draws"], u["sampling"]["full_ring_draws"]) for u in updates}
    if sampling != {(1024, 1024, 512, 512)}:
        raise ValueError(f"Unexpected expert and online sampling counts: {sampling}")
    columns = ("iteration", "elapsed_s", "valid_transitions", "invalid_transitions",
               "normal_task_failures", "numerical_failures")
    totals = dict.fromkeys(columns[2:], 0)
    with (root / "training_blocks.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(*columns, *LOSSES, "grad"), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            for key in totals:
                totals[key] += row[key]
            writer.writerow({key: row[key] for key in columns} | {
                key: float(np.mean([u[key] for u in row["losses"]])) for key in (*LOSSES, "grad")
            })
    (root / "training_statistics.json").write_text(json.dumps({
        "first_update_block": rows[0]["iteration"], "last_update_block": rows[-1]["iteration"],
        "blocks": len(rows), "updates": len(updates), **totals,
        "rows_per_update": list(next(iter(sampling))),
        "teacher_executed": sum(c["teacher_executed"] for r in rows for c in r["collection"]),
        "grad_norm_max": max(u["grad"] for u in updates),
        "peak_cuda_mib": max(r["peak_cuda_mib"] for r in rows),
    }, indent=2) + "\n")


def plot_training(root, rows, development):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    minutes = np.array([row["elapsed_s"] for row in rows]) / 60
    fig, axes = plt.subplots(2, 2, layout="constrained", figsize=(10, 6))
    for label, axis in zip(("action", "latent", "jaw"), axes.flat, strict=False):
        for source in ("expert", "online"):
            values = [np.mean([update[f"{source}_{label}"] for update in row["losses"]]) for row in rows]
            width = min(25, len(values))
            axis.plot(minutes[width - 1:], np.convolve(values, np.ones(width) / width, mode="valid"),
                      label=source)
        axis.set_ylabel(f"{label.title()} loss")
        axis.set_yscale("log")
        axis.legend()
    axis = axes[1, 1]
    time = [r["elapsed_s"] / 60 for r in development]
    axis.plot(time, [r["score"][0] for r in development], "o-", label="Complete layouts")
    axis.plot(time, [r["score"][1] for r in development], "s-", label="Ball placements")
    axis.set_ylabel("Four-layout development set")
    axis.legend()
    for axis in axes.flat:
        axis.set_xlabel("Cumulative training time (min)")
        axis.grid(alpha=.2)
    fig.savefig(root / "training.png", dpi=150)
    plt.close(fig)


def main(root):
    development = [json.loads(path.read_text()) for path in sorted(root.glob(
        "train/development_*/results.json"
    ))]
    summary = {}
    layouts = None
    for policy in POLICIES:
        fixture = root / f"validation_{policy}"
        data = json.loads((fixture / "results.json").read_text())
        rows = data["scenes"]
        observed = [(r["episode_id"], r["layout"], r["path"]) for r in rows]
        if layouts is None:
            layouts = observed
        if observed != layouts or len(rows) != 20 or data["oracle_gripper"] or data["rsi_diagnostic"]:
            raise ValueError("Expected identical fixed 20-layout birth evaluation with autonomous jaw")
        summary[policy] = validation_summary(fixture, rows)
    (root / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (root / "development_curve.json").write_text(json.dumps([
        {key: value for key, value in row.items() if key != "scenes"} for row in development
    ], indent=2) + "\n")
    with (root / "train/training.jsonl").open() as stream:
        training = list(map(json.loads, stream))
    training_statistics(root, training)
    plot_training(root, training, development)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
