"""Create training, checkpoint, and steady-state lateral comparison figures."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation


COLORS = ("#dd7634", "#397bb7", "#158669")


def plot_training(root, output):
    lines = (root / "checkpoints/metrics.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    first = next(row for row in rows if row["actor_loss"] is not None)
    updated = [row for row in rows if row["actor_loss"] is not None]
    minutes = (np.asarray([row["elapsed_s"] for row in updated]) - first["elapsed_s"]) / 60.
    panels = (
        ("Actor loss", [row["actor_loss"] for row in updated]),
        ("Critic loss", [row["critic_loss"] for row in updated]),
        ("Replay lateral velocity MAE (m/s)", [row["velocity_mae"][1] for row in updated]),
        ("Effective Actor updates", [row["actor_optimizer_steps"] - rows[0]["actor_optimizer_steps"] for row in updated]),
    )
    fig, axes = plt.subplots(2, 2, figsize=(9., 5.5), sharex=True, layout="constrained")
    for axis, (title, values) in zip(axes.flat, panels, strict=True):
        axis.plot(minutes, values, color=COLORS[1], linewidth=1.4)
        axis.set_ylabel(title)
        axis.grid(alpha=.18)
    for axis in axes[-1]:
        axis.set_xlabel("Minutes since first logged Actor update")
    fig.savefig(output / "training_curves.png", dpi=160)
    plt.close(fig)


def plot_scores(root, output):
    with (root / "evaluation/lateral_trials.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    metrics = (
        ("target_axis_bias_m_s", "Mean absolute velocity bias (m/s)"),
        ("target_axis_rmse_m_s", "Velocity RMSE (m/s)"),
        ("peak_lift_mm", "Trial peak wheel clearance (mm)"),
        ("diagonal_alternations_hz", "Diagonal alternations (Hz)"),
        ("support_axial_slip_m_s", "Support-wheel axial slip (m/s)"),
        ("phase_invariant_tracking_score", "Phase-invariant tracking score"),
    )
    names = {"before": "V9", "minute_10": "10 min", "minute_20": "20 min",
             "minute_30": "30 min", "expert": "MPC-WBC"}
    observed = {row["policy"] for row in rows}
    stages = [stage for stage in names if stage in observed]
    labels = [names[stage] for stage in stages]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.0), layout="constrained")
    for axis, (key, title) in zip(axes.flat, metrics, strict=True):
        for speed, color in zip((.05, .10, .20, .40), (*COLORS, "#6551a3"), strict=True):
            y = []
            for stage in stages:
                values = [float(row[key]) for row in rows if row["policy"] == stage and
                          np.isclose(abs(float(row["speed"])), speed) and row.get(key)]
                if key == "target_axis_bias_m_s":
                    values = np.abs(values)
                y.append(np.mean(values) if len(values) else np.nan)
            axis.plot(labels, y, color=color, marker="o", linewidth=1.35, label=f"±{speed:.2f} m/s")
        axis.set_ylabel(title)
        axis.tick_params(axis="x", labelrotation=20)
        axis.grid(alpha=.18)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(output / "checkpoint_comparison.png", dpi=160)
    plt.close(fig)


def traces(root, bank, manifest, speed, final_stage):
    motion = next(row for row in manifest["motions"] if row["nominal_command"] == [0., speed, 0.])
    with np.load(bank / motion["file_path"], allow_pickle=False) as expert:
        dt = manifest["dt"]
        selected = np.flatnonzero(np.isclose(expert["command"][:, 1], speed))
        n = min(len(selected), round(3. / dt))
        indices = selected[:n]
        yaw = Rotation.from_quat(expert["base_quat"][indices], scalar_first=True).as_euler("xyz")[:, 2]
        x, y = expert["base_lin_vel"][indices, :2].T
        records = [("MPC-WBC", -np.sin(yaw)*x + np.cos(yaw)*y,
                    expert["contact_point"][indices, :, 2].max(-1),
                    expert["contact_mask"][indices].astype(bool))]
    for label, name in (("Before HAD", "before"), (f"After {int(final_stage[-2:])} min", final_stage)):
        with np.load(root / f"evaluation/{name}/telemetry.npz", allow_pickle=False) as data:
            select = np.isclose(data["commands"][:, 1], speed) & ~data["envelope"].astype(bool)
            lane = np.flatnonzero(select)[0]
            start = round(2. / dt)
            values = data["values"][start:min(start + n, int(data["first_done"][lane])), lane]
            records.append((label, values[:, 1], values[:, 10:14].max(-1), values[:, 6:10] > .5))
    return dt, records


def plot_motion(root, bank, output):
    manifest = json.loads((bank / "manifest.json").read_text())
    final_stage = max(path.parent.name for path in (root / "evaluation").glob("minute_*/telemetry.npz"))
    for speed in (.05, .20):
        dt, records = traces(root, bank, manifest, speed, final_stage)
        fig, axes = plt.subplots(5, 1, figsize=(10., 6.), sharex=True, layout="constrained",
                                 gridspec_kw={"height_ratios": [2, 2, 1, 1, 1]})
        for i, (label, vy, lift, support) in enumerate(records):
            time = np.arange(len(vy)) * dt
            axes[0].plot(time, vy, label=label, color=COLORS[i], linewidth=1.1)
            axes[1].plot(time, np.maximum(0., lift)*1000, color=COLORS[i], linewidth=1.1)
            if len(time):
                axes[i + 2].imshow(support.T, aspect="auto", interpolation="nearest", origin="upper",
                                   extent=(0, len(time)*dt, 3.5, -.5), cmap="Greens", vmin=0., vmax=1.)
            axes[i + 2].set_yticks(range(4), ("FL", "FR", "RL", "RR"), fontsize=7)
            axes[i + 2].set_ylabel(label, fontsize=7)
        axes[0].axhline(speed, color="#333333", linestyle="--", linewidth=.8, label="Command")
        axes[0].set_ylabel("Lateral speed (m/s)")
        axes[0].legend(ncol=4, fontsize=8)
        axes[1].set_ylabel("Peak clearance (mm)")
        axes[-1].set_xlabel("Time within steady interval (s)")
        fig.savefig(output / f"lateral_{int(speed * 100):02d}.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--motion-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    plot_training(args.run, args.output)
    plot_scores(args.run, args.output)
    plot_motion(args.run, args.motion_bank, args.output)


if __name__ == "__main__":
    main()
