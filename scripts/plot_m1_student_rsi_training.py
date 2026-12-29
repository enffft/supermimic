#!/usr/bin/env python3
"""Plot checkpoint evaluation and completed Student RSI practice by interval."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save(fig, path):
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stages = json.loads(args.audit.read_text())["formal"]["evaluations"]
    args.output.mkdir(parents=True, exist_ok=True)
    time = np.array([row["additional_s"] / 60 for row in stages])
    ticks = list(range(0, 181, 30))
    colours = ("#006d77", "#d97706", "#6b45a7", "#aa264d")
    counts = np.array([row["per_target_possible_lift_placed"] for row in stages])
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, layout="constrained")
    for target, colour in enumerate(colours):
        axes[0].plot(
            time,
            counts[:, target, 2] / counts[:, target, 0] * 100,
            ".-",
            color=colour,
            label=f"Ball {target + 1}",
        )
    axes[0].set(ylabel="Ball placement (%)", ylim=(-2, 104))
    axes[0].legend(ncol=4)
    axes[1].plot(
        time,
        [stage["placement_count"] / 50 * 100 for stage in stages],
        ".-",
        label="Total placements /50",
    )
    axes[1].plot(
        time, [stage["success"] / 20 * 100 for stage in stages], ".-", label="Complete tasks /20"
    )
    axes[1].axhline(23 / 50 * 100, ls=":", color="tab:blue", label="30499 placements")
    axes[1].axhline(7 / 20 * 100, ls=":", color="tab:orange", label="30499 complete")
    axes[1].set(
        xlabel="Formal training minutes",
        ylabel="Fixed validation (%)",
        xticks=ticks,
        ylim=(-2, 104),
    )
    axes[1].legend(ncol=2)
    for axis in axes:
        axis.grid(alpha=0.20)
    save(fig, args.output / "multiball_progress.png")

    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, layout="constrained")
    inventory = np.array([row["rsi_inventory"] for row in stages]).sum(-1)
    fractions = np.array([row["stage_rsi"]["fraction"] for row in stages[1:]]) * 100
    for i, (source, colour) in enumerate(
        zip(
            ("Birth", "Teacher reference", "Student visited", "Student failure"),
            colours,
            strict=True,
        )
    ):
        axes[0].plot(time[1:], fractions[:, i], ".-", color=colour, label=source)
    axes[0].set(ylabel="Actual starts (%)")
    axes[0].legend(ncol=2)
    axes[1].plot(time, inventory[:, 0], ".-", label="Visited pool")
    axes[1].plot(time, inventory[:, 1], ".-", label="Failure pool")
    axes[1].set(ylabel="Stored snapshots")
    axes[1].legend()
    flow = np.array([row["stage_rsi"]["flow"][1] for row in stages[1:]]).sum(-1)
    completed, failed = flow[:, 3], flow[:, 4]
    rate = np.divide(
        completed - failed,
        completed,
        out=np.full_like(completed, np.nan, dtype=float),
        where=completed > 0,
    )
    for target, colour in enumerate(colours):
        axes[2].plot(
            time[1:], 100 * rate[:, target], ".-", color=colour, label=f"Ball {target + 1}"
        )
    axes[2].set(
        xlabel="Formal training minutes",
        ylabel="Failure RSI recovery (%)",
        xticks=ticks,
        ylim=(-2, 104),
    )
    axes[2].legend(ncol=4)
    for axis in axes:
        axis.grid(alpha=0.20)
    save(fig, args.output / "failure_rsi_progress.png")


if __name__ == "__main__":
    main()
