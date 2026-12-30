"""Plot native SHAC training metrics by command category and wall time."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CATEGORIES = ("forward_backward", "lateral", "yaw", "composite", "standing")
AXES = ("vx", "vy", "wz")
MOTION_COSTS = (
    ("leg_position", "Leg position cost"),
    ("leg_motion", "Leg motion cost"),
    ("wheel_velocity", "Wheel speed cost"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.metrics.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError("Empty training metrics")
    minutes = np.array([r["wall_seconds"] / 60 for r in rows])
    full_motion = "full_window_motion_cost" in rows[-1]["categories"][CATEGORIES[0]]
    fig, axs = plt.subplots(
        3 if full_motion else 2,
        3,
        figsize=(13, 9 if full_motion else 7),
        constrained_layout=True,
        sharex=True,
    )
    for ax, axis in zip(axs[0], AXES, strict=True):
        for kind in CATEGORIES:
            values = [r["categories"][kind]["velocity_rmse"][axis] for r in rows]
            if any(value is not None for value in values):
                ax.plot(minutes, np.array(values, dtype=float), label=kind, linewidth=1)
        ax.set_ylabel(f"{axis} RMSE ({'rad/s' if axis == 'wz' else 'm/s'})")
    for kind in CATEGORIES:
        values = [r["categories"][kind]["fall_rate"] for r in rows]
        if any(value is not None for value in values):
            axs[1, 0].plot(minutes, 1000 * np.array(values, dtype=float), label=kind, linewidth=1)
    axs[1, 0].set_ylabel("Falls / 1,000 control steps")
    axs[1, 1].plot(minutes, [r["actor_grad_norm"] for r in rows], label="Actor gradient")
    axs[1, 1].plot(minutes, [r["critic_mse"] for r in rows], label="Critic MSE")
    axs[1, 1].set_yscale("log")
    axs[1, 1].legend()
    axs[1, 2].plot(minutes, [r["control_steps_per_second"] for r in rows])
    axs[1, 2].set_ylabel("Physical control steps / s")
    axs[0, 1].legend()
    if full_motion:
        for ax, (key, label) in zip(axs[2], MOTION_COSTS, strict=True):
            for kind in CATEGORIES:
                category = [row["categories"][kind] for row in rows]
                recent = [entry["tracking_cost"][key] for entry in category]
                full = [entry.get("full_window_motion_cost", {}).get(key) for entry in category]
                if not any(value is not None for value in full):
                    continue
                (line,) = ax.plot(minutes, np.array(recent, dtype=float), linewidth=1)
                ax.plot(
                    minutes, np.array(full, dtype=float), "--", color=line.get_color(), linewidth=1
                )
            ax.set_ylabel(label)
        axs[2, 1].set_title("Full reference window dashed")
    for ax in axs[-1]:
        ax.set_xlabel("Training minutes")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
