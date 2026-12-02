"""Render Go2W offline and PPO diagnostics from saved run artifacts."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from tools.go2w_motion import FIELDS
from tools.go2w_motion.torque_annotator import ACCELERATIONS, LABELS, Annotator


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def save(figure, output, name):
    figure.tight_layout()
    figure.savefig(output / f"{name}.png", dpi=140)
    plt.close(figure)


def plot_contacts(pilot, output):
    rows = json.loads((pilot / "manifest.json").read_text())["motions"]
    entry = max(
        (
            row
            for row in rows
            if row["motion_category"] == "lateral" and row["dynamics"]["valid_fraction"] > 0.95
        ),
        key=lambda row: row["dynamics"]["transition_torque_jump_max_nm"],
    )
    with np.load(pilot / entry["file_path"]) as shard:
        index = entry["shard_clip_index"]
        start, end = shard["offsets"][index : index + 2]
        clip = {
            key: shard[key][start:end] if shape[0] == "T" else shard[key][index]
            for key, (shape, *_) in (FIELDS | LABELS).items()
        }
    annotator = Annotator("mujoco")
    annotator.config["normal_cap_weight_fraction"] = 0.0
    prior, _, _ = annotator.annotate(clip, {name: clip[name] for name in ACCELERATIONS})
    transitions = np.flatnonzero(np.any(np.diff(clip["contact_mask"], axis=0), axis=1))
    _, joint = np.unravel_index(
        np.abs(np.diff(prior["joint_torque"], axis=0)[transitions]).argmax(),
        (len(transitions), 16),
    )
    figure, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    time = clip["time"]
    for wheel, color, name in zip(range(4), ("C0", "C1", "C2", "C3"), ("FL", "FR", "RL", "RR")):
        axes[0].plot(time, clip["contact_force"][:, wheel, 2], color=color, label=name)
        axes[0].plot(time, prior["contact_force"][:, wheel, 2], "--", color=color, alpha=0.6)
    for axis, values, label in zip(
        axes[1:],
        (("joint_torque", joint), ("joint_torque", 12)),
        (f"Joint {joint} torque (Nm)", "FL wheel torque (Nm)"),
    ):
        key, column = values
        axis.plot(time, prior[key][:, column], "--", label="Binary contact")
        axis.plot(time, clip[key][:, column], label="Continuous loading")
        axis.set_ylabel(label)
    axes[0].set_ylabel("Normal force (N)")
    axes[0].set_title(
        f"{entry['motion_id']} · lateral command {entry['nominal_command'][1]:+.2f} m/s"
    )
    for axis in axes:
        axis.legend(loc="best", ncol=2)
    axes[-1].set_xlabel("Time (s)")
    save(figure, output, "contact_loading")


def plot_commands(dataset, output):
    rows = json.loads((dataset / "manifest.json").read_text())["motions"]
    commands = np.asarray([row["nominal_command"] for row in rows])
    valid = np.asarray([row["dynamics"]["valid_fraction"] > 0 for row in rows])
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for j, (axis, label) in enumerate(zip(axes, ("vx (m/s)", "vy (m/s)", "wz (rad/s)"))):
        bins = np.arange(commands[:, j].min() - 0.005, commands[:, j].max() + 0.015, 0.01)
        nonzero = commands[:, j] != 0
        axis.hist(commands[nonzero, j], bins=bins, histtype="step", label="Generated")
        axis.hist(
            commands[valid & nonzero, j], bins=bins, histtype="step", label="Has valid torque"
        )
        axis.set_xlabel(label)
    axes[0].set_ylabel("Clips per grid point")
    axes[0].legend()
    save(figure, output, "velocity_coverage")


def plot_pretraining(pretrain, output):
    rows = read_jsonl(pretrain / "tvae.jsonl")
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for split in ("train", "validation"):
        counts = [row["epoch"] for row in rows]
        metrics = np.asarray([row[split] for row in rows])
        axes[0].semilogy(counts, metrics[:, 1], label=split)
        axes[1].plot(counts, metrics[:, 2], label=split)
    for axis, label in zip(axes, ("Reconstruction", "KL per latent dimension")):
        axis.set_xlabel("Epoch")
        axis.set_ylabel(label)
        axis.legend()
    save(figure, output, "tvae_curves")

    figure, axes = plt.subplots(1, 2, figsize=(8, 4))
    with np.load(pretrain / "torque_validation_sample.npz") as sample:
        for j, (axis, joints) in enumerate(zip(axes, (slice(0, 12), slice(12, 16)))):
            ref = sample["reference"][:, joints].ravel()
            pred = sample["prediction"][:, joints].ravel()
            bound = [min(ref.min(), pred.min()), max(ref.max(), pred.max())]
            axis.plot(bound, bound, color=".65")
            axis.scatter(ref, pred, s=4, alpha=0.2)
            axis.set_xlabel("Reference torque (Nm)")
            axis.set_ylabel("Predicted torque (Nm)")
            axis.set_title(("Leg joints", "Wheels")[j])
    save(figure, output, "decoder_prediction")


def plot_policy(progress, evaluation, output):
    rows = read_jsonl(progress)
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    seconds = [row["training_seconds"] for row in rows]
    for i, axis in enumerate(axes):
        for label in ("ff", "fb", "total"):
            axis.plot(seconds, [row[f"tau_{label}_rms"][i] for row in rows], label=label.upper())
        axis.set_title(("Leg joints", "Wheels")[i])
        axis.set_xlabel("PPO training time (s)")
        axis.set_ylabel("RMS torque (Nm)")
        axis.legend()
    save(figure, output, "ppo_effort")
    rows = json.loads(evaluation.read_text())
    figure, axes = plt.subplots(3, 1, figsize=(8, 7))
    with np.load(evaluation.with_suffix(".npz")) as results:
        for j, (axis, name) in enumerate(zip(axes, ("0:0.2", "1:0.1", "2:0.3"))):
            i = next(i for i, row in enumerate(rows) if row["name"] == name)
            end = int(results["duration_steps"][i])
            time = 0.02 * np.arange(end)
            seen = results["observed"][:end, i]
            axis.plot(time, results["command"][:end, i, j], "--", label="Command")
            axis.plot(time[seen], results["velocity"][:end, i, j][seen], label="Measured")
            axis.set_ylabel(("vx (m/s)", "vy (m/s)", "wz (rad/s)")[j])
            axis.legend()
    axes[-1].set_xlabel("Time (s)")
    save(figure, output, "ppo_tracking")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "dataset", "pretrain", "progress", "evaluation", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plot_contacts(args.pilot, args.output)
    plot_commands(args.dataset, args.output)
    plot_pretraining(args.pretrain, args.output)
    plot_policy(args.progress, args.evaluation, args.output)


if __name__ == "__main__":
    main()
