"""Plot and render actual and reference motion from a stored physical replay."""

from pathlib import Path

import mujoco
import numpy as np

from supermimic.sugarv2.ball_replay import render
from supermimic.sugarv2.ball_teacher import QD, TCP, WHEELS
from supermimic.sugarv2.dynamic_execution import TORQUE_INDICES, TORQUE_JOINT_NAMES
from supermimic.sugarv2.dynamic_priors import servo_parameters
from supermimic.sugarv2.dynamic_reference import DT


def visualize(directory, episode_id):
    from matplotlib import pyplot as plt

    directory = Path(directory)
    replay = directory / f"{episode_id:04d}.npz"
    with np.load(replay, allow_pickle=False) as archive:
        trace = {key: archive[key] for key in archive.files}
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    mujoco.mj_saveModel(model, str(directory / "scene.mjb"), None)

    figure, plots = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for axis, actual, reference, title in (
        (plots[0], trace["state"][:, :2], trace["reference_root"][:, :2], "Base XY"),
        (plots[1], trace["state"][:, TCP][:, :2], trace["reference_tcp"][:, :2], "TCP XY"),
    ):
        axis.plot(*reference.T, "--", label="Reference")
        axis.plot(*actual.T, label="MuJoCo")
        axis.set(xlabel="X (m)", ylabel="Y (m)", title=title)
        axis.axis("equal")
        axis.legend()
    figure.savefig(directory / "trajectory.png", dpi=150)
    plt.close(figure)

    time = np.arange(len(trace["state"])) * DT
    kp = servo_parameters(model)[2][list(TORQUE_INDICES)]
    figure, axes = plt.subplots(4, 2, sharex=True, figsize=(11, 11), layout="constrained")
    for column, joint in enumerate((1, 13)):
        for key, label in (("table", "B table"), ("feedforward", "Applied before projection")):
            if key in trace:
                axes[0, column].plot(time, trace[key][:, joint], label=label)
        axes[0, column].set(title=TORQUE_JOINT_NAMES[joint], ylabel="Feedforward (N m)")
        axes[0, column].legend()
        nominal = trace["exec41"][:, TORQUE_INDICES[joint]]
        target = nominal + trace["exec41"][:, 23 + joint] / kp[joint]
        axes[1, column].plot(time, nominal, label="Motion target")
        axes[1, column].plot(time, target, label="Composed target")
        axes[1, column].set(ylabel="Joint target (rad)")
        axes[1, column].legend()

    errors = trace["reference_errors"]
    for index, label in ((1, "Yaw"), (3, "Tilt"), (4, "Leg"), (5, "Arm")):
        axes[2, 0].plot(time, errors[:, index], label=label)
    for index, label in ((0, "Base XY"), (2, "Height"), (6, "TCP")):
        axes[2, 1].plot(time, errors[:, index], label=label)
    for column, units in enumerate(("rad", "m")):
        axes[2, column].set(ylabel=f"Tracking error ({units})")
        axes[2, column].legend()
    wheels = list(WHEELS)
    for axis, values, label in (
        (axes[3, 0], trace["exec41"][:, wheels], "Wheel command"),
        (axes[3, 1], trace["state"][:, QD][:, wheels], "Measured wheel speed"),
    ):
        axis.plot(time, values)
        axis.set(xlabel="Time (s)", ylabel=f"{label} (rad/s)")
    if "perturbation_active" in trace:
        active = trace["perturbation_active"].astype(bool)
        starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
        stops = np.flatnonzero(active & ~np.r_[active[1:], False]) + 1
        for axis in axes.flat:
            for start, stop in zip(starts, stops, strict=True):
                axis.axvspan(start * DT, stop * DT, color="gray", alpha=0.15, linewidth=0)
    figure.savefig(directory / "control.png", dpi=150)
    plt.close(figure)

    for mode, key in (("actual", "qpos"), ("reference", "reference_qpos")):
        target = directory / f"{mode}_rollout.npz"
        np.savez(target, qpos=trace[key], dt=DT)
        render(directory, mode, directory / f"{mode}.mp4", anchor_geom="basket_0")
        target.unlink()
