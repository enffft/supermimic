#!/usr/bin/env python3
"""Produce lightweight DAgger learning curves and physical/performance summaries."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PHASES = ("approach", "turn", "grasp", "lift", "transport", "align", "deposit", "retreat")


def read_json(path):
    return json.loads(path.read_text())


def summarize_evaluation(data):
    rows = data["scenes"] if isinstance(data, dict) else data
    return {
        "scenes": len(rows),
        "success": sum(row["success"] for row in rows),
        "placements": sum(row["placements"] for row in rows),
        "first_lifts": sum(row["first_lift"] for row in rows),
        "first_captures": sum(row["first_assisted_capture"] for row in rows),
        "falls": sum(row["falls"] for row in rows),
        "drops": sum(row["drops"] for row in rows),
        "effective_seconds": float(np.mean([row["effective_execution_s"] for row in rows])),
        "coverage": float(np.mean([row["reference_coverage"] for row in rows])),
        "progress": float(np.mean([row["reference_progress"] for row in rows])),
        "coverage_tracking_score": float(np.mean([row["coverage_tracking_score"] for row in rows])),
        **{key: float(np.mean([row["tracking"][key] for row in rows]))
           for key in ("leg_rad", "arm_rad", "tcp_m", "base_xy_m")},
    }


def write_csv(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(run, output):
    output.mkdir(parents=True, exist_ok=True)
    dev = []
    best = None
    for path in sorted(run.glob("development_*/results.json")):
        data = read_json(path)
        row = {"iteration": int(path.parent.name.split("_")[-1]),
               "minutes": data["elapsed_s"] / 60,
               "steps": data["steps"], **summarize_evaluation(data)}
        dev.append(row)
        score = tuple(data["score"])
        if best is None or score > best[0]:
            best = score, row
    write_csv(output / "development.csv", dev)

    windows = {}
    with (run / "training.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            minute = int(row["elapsed_s"] / 300) * 5
            window = windows.setdefault(minute, {
                "rows": [], "visits": np.zeros(8), "failures": np.zeros(8),
                "progress_sum": 0., "birth_lengths": [],
            })
            # Retain scalar performance counters only.
            window["rows"].append({key: value for key, value in row.items()
                                   if isinstance(value, (int, float))}
                                  | {"physics_s": sum(c["physics_s"] for c in row["collection"]),
                                     "inference_s": sum(c["inference_s"] for c in row["collection"]),
                                     "replay_s": sum(c["replay_s"] for c in row["collection"]),
                                     "loss": np.mean([c["total"] for c in row["losses"]]),
                                     "gpu_utilization": row.get("gpu_devices", [{}])[0].get("utilization_pct", np.nan)})
            for c in row["collection"]:
                window["visits"] += c["phase_visits"]
                window["failures"] += c["phase_failures"]
                window["progress_sum"] += c["failure_reference_progress_sum"]
                window["birth_lengths"].extend(length / 50 for length, source in zip(
                    c["episode_lengths"], c["episode_sources"], strict=True) if source == 0)
    metrics, phase_rows = [], []
    previous_reset = 0.
    for minute, window in sorted(windows.items()):
        rows = window["rows"]
        total = sum(r["collected_transitions"] for r in rows)
        valid = sum(r["valid_transitions"] for r in rows)
        seconds = sum(r["collected_transitions"] / r["end_to_end_steps_s"] for r in rows)
        failures = window["failures"].sum()
        gpu = [r["gpu_utilization"] for r in rows if np.isfinite(r["gpu_utilization"])]
        reset = rows[-1]["reset_seconds"] - previous_reset
        previous_reset = rows[-1]["reset_seconds"]
        metrics.append({
            "minute": minute, "blocks": len(rows), "steps": rows[-1]["steps"],
            "collected": total, "valid": valid, "valid_ratio": valid / total,
            "normal_task_failures": int(failures),
            "numerical_failures": sum(r["numerical_failures"] for r in rows),
            "mean_failure_progress": window["progress_sum"] / max(1, failures),
            "mean_birth_episode_seconds": float(np.mean(window["birth_lengths"])) if window["birth_lengths"] else 0.,
            "physical_steps_s": total / sum(r["physics_s"] for r in rows),
            "end_to_end_steps_s": total / seconds, "valid_samples_s": valid / seconds,
            "gpu_updates_s": float(np.mean([r["updates_per_s"] for r in rows])),
            "mean_gpu_util_pct": float(np.mean(gpu)) if gpu else 0.,
            "mean_cpu_cores": float(np.mean([r["cpu_core_equivalents"] for r in rows])),
            "peak_cuda_mib": max(r["peak_cuda_mib"] for r in rows),
            "peak_rss_mib": max(r["peak_rss_mib"] for r in rows),
            "replay_bytes": rows[-1]["replay_bytes"], "reset_seconds": reset,
            "physical_fraction": sum(r["physics_s"] for r in rows) / seconds,
            "inference_fraction": sum(r["inference_s"] for r in rows) / seconds,
            "replay_fraction": sum(r["replay_s"] for r in rows) / seconds,
            "reset_fraction": reset / seconds,
            "mean_loss": float(np.mean([r["loss"] for r in rows])),
        })
        phase_rows.append({"minute": minute, **{name: float(1000 * f / max(1, v))
                          for name, f, v in zip(PHASES, window["failures"], window["visits"], strict=True)}})
    write_csv(output / "training.csv", metrics)
    write_csv(output / "phase_failures_per_1000_valid.csv", phase_rows)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    x = [r["minutes"] for r in dev]
    axes[0, 0].plot(x, [r["effective_seconds"] for r in dev], "o-")
    axes[0, 0].set_ylabel("Effective execution (s)")
    axes[0, 1].plot(x, [r["coverage"] for r in dev], "o-", color="#197a84")
    axes[0, 1].set_ylabel("Reference coverage")
    for key, label in (("placements", "Placements"), ("first_lifts", "First lifts"), ("success", "Complete tasks")):
        axes[1, 0].plot(x, [r[key] for r in dev], "o-", label=label)
    axes[1, 0].legend()
    axes[1, 0].set_ylabel("Fixed development set count")
    for phase in PHASES:
        axes[1, 1].plot([r["minute"] for r in phase_rows], [r[phase] for r in phase_rows], label=phase)
    axes[1, 1].set_ylabel("Failures / 1,000 valid transitions")
    axes[1, 1].legend(ncol=2, fontsize=8)
    for ax in axes.flat:
        ax.set_xlabel("Training minutes")
        ax.grid(alpha=.22)
    fig.savefig(output / "learning_curves.png", dpi=160)
    plt.close(fig)
    result = {"best": best[1], "final": dev[-1], "initial": dev[0],
              "pool": read_json(run.parent / "pool/manifest.json"),
              "training": read_json(run / "summary.json"),
              "overhead": [json.loads(line) for line in (run / "overhead.jsonl").read_text().splitlines()]}
    (output / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.run, args.output)
