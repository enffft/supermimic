"""Plot an annotated Go2W clip from a legacy NPZ or an offline torque shard."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import FIELDS, LEGS
from .quality_check import load_clip
from .torque_annotator import LABELS


def read_motion(dataset, motion):
    manifest = json.loads((dataset / "manifest.json").read_text())
    row = next((row for row in manifest["motions"] if row["motion_id"] == motion), None)
    if row is None:
        raise ValueError(f"Unknown motion: {motion}")
    dataset = dataset.resolve()
    path = (dataset / row["file_path"]).resolve()
    if not path.is_relative_to(dataset):
        raise ValueError("Clip path escaped dataset")
    if "shard_clip_index" not in row:
        return load_clip(path)
    index = row["shard_clip_index"]
    with np.load(path, allow_pickle=False) as arrays:
        begin, end = arrays["offsets"][index : index + 2]
        return {
            key: arrays[key][begin:end] if shape[0] == "T" else arrays[key][index]
            for key, (shape, *_) in (FIELDS | LABELS).items()
        }


def plot(clip, output, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time = clip["time"]
    fig, ax = plt.subplots(4, 2, sharex=True, figsize=(12, 10), layout="constrained")
    quat = clip["base_quat"]
    w, x, y, z = quat.T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    vx, vy = clip["base_lin_vel"][:, :2].T
    vel = np.column_stack(
        (
            np.cos(yaw) * vx + np.sin(yaw) * vy,
            -np.sin(yaw) * vx + np.cos(yaw) * vy,
            clip["base_ang_vel"][:, 2],
        )
    )
    for i, name in enumerate(("vx", "vy", "wz")):
        (line,) = ax[0, 0].plot(time, vel[:, i], label=name)
        ax[0, 0].plot(time, clip["command"][:, i], "--", color=line.get_color())
    ax[0, 0].set_title("Reference velocity and command (dashed)")
    ax[0, 0].legend(ncol=3, fontsize=8)
    for wheel, leg in enumerate(LEGS):
        ax[1, 0].plot(
            time,
            clip["torque_leg_ff"][:, 3 * wheel : 3 * wheel + 3],
            label=[f"{leg} {joint}" for joint in ("hip", "thigh", "calf")],
        )
        ax[2, 0].plot(time, clip["torque_wheel_ff"][:, wheel], label=leg)
        ax[3, 0].step(time, wheel + 0.65 * clip["contact_mask"][:, wheel], where="post")
        for index in range(3):
            ax[index, 1].plot(time, clip["contact_force"][:, wheel, index], label=leg)
    for index, force in enumerate(("Fx", "Fy", "Fz")):
        ax[index, 1].set_ylabel(f"{force} (N)")
    ax[1, 0].set_ylabel("Leg torque (Nm)")
    ax[1, 0].legend(ncol=4, fontsize=6)
    ax[2, 0].set_ylabel("Wheel torque (Nm)")
    ax[2, 0].legend(ncol=4, fontsize=8)
    ax[0, 1].legend(ncol=4, fontsize=8)
    ax[3, 0].set_yticks(range(4), LEGS)
    ax[3, 0].set_ylabel("Contact")
    ax[3, 1].plot(time, clip["dynamics_residual_normalized"])
    ax[3, 1].fill_between(
        time,
        0,
        1,
        where=~clip["torque_valid"],
        transform=ax[3, 1].get_xaxis_transform(),
        color="tab:red",
        alpha=0.14,
    )
    ax[3, 1].set_ylabel("Normalized base residual")
    for sub in ax[-1]:
        sub.set_xlabel("Time (s)")
    for sub in ax.ravel():
        sub.grid(alpha=0.2)
    fig.suptitle(title)
    with Path(output).open("xb") as stream:
        fig.savefig(stream, dpi=110, format="png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--motion", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(read_motion(args.dataset, args.motion), args.output, args.motion)


if __name__ == "__main__":
    main()
