#!/usr/bin/env python3
"""Plot fixed-window mastery, real supervision exposure and complete-task performance."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = json.loads(args.audit.read_text())
    rows = data["formal"]["evaluations"]
    origin = rows[0]["elapsed_s"]
    minutes = [(row["elapsed_s"] - origin) / 60 for row in rows]
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    ax = axes[0, 0]
    for name, label in (("all", "All eight cases"), ("diagnosed", "Four diagnosed"),
                        ("new", "Four new")):
        ax.plot(minutes, [row["panel"][name]["passed"] for row in rows], ".-", label=label)
    ax.set(ylabel="Complete rotation + initial swing", ylim=(-.25, 8.25))
    ax.legend(loc="best")
    ax = axes[0, 1]
    cases = rows[0]["cases"]
    by_exposure = {}
    for serial in map(str, cases["panel"]):
        amounts = tuple(
            (row["cases"]["cases"][serial]["total_supervised_draws"] -
             cases["cases"][serial]["total_supervised_draws"]) / 1000 for row in rows
        )
        by_exposure.setdefault(amounts, []).append(cases["cases"][serial]["source_snapshot_id"])
    for amounts, case_ids in by_exposure.items():
        label = str(case_ids[0]) if len(case_ids) == 1 else f"{len(case_ids)} cases with identical counts"
        ax.plot(minutes, amounts, ".-", label=label)
    ax.set(ylabel="Supervised draws per case (thousands)")
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    for ball in range(4):
        ax.plot(minutes, [row["full_tasks"]["placements_by_ball"][ball] for row in rows],
                ".-", label=f"Ball {ball + 1}")
    ax.axhline(data["smoke"]["evaluations"][0]["full_tasks"]["placements_by_ball"][0],
               color="gray", linestyle=":", label="30499 first ball")
    ax.set(ylabel="Placements on 20 fixed validation layouts")
    ax.legend(ncol=2, fontsize=8)
    ax = axes[1, 1]
    for key, label in (("anchor_leg_rmse", "Leg RMSE"), ("anchor_wheel_rmse", "Wheel RMSE"),
                       ("anchor_arm_rmse", "Arm RMSE"), ("anchor_latent_mse", "Latent MSE")):
        baseline = data["smoke"]["evaluations"][0]["anchor"][key]
        ax.plot(minutes, [row["anchor"][key] / baseline for row in rows], ".-", label=label)
    ax.axhline(1, color="gray", linestyle=":")
    ax.set(ylabel="Fixed Anchor error / 30499")
    ax.legend(ncol=2, fontsize=8)
    for ax in axes.flat:
        ax.set(xlabel="Effective formal training minutes", xticks=(0, 10, 20, 30))
        ax.grid(axis="y", alpha=.2)
    figure.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
