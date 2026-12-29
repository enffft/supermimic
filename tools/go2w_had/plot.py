"""Plot native SHAC training metrics by command category and wall time."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CATEGORIES = ("forward_backward", "lateral", "yaw", "composite", "standing")
AXES = ("vx", "vy", "wz")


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
    fig, axs = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True, sharex=True)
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
    for ax in axs[1]:
        ax.set_xlabel("Training minutes")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
