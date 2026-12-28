#!/usr/bin/env python3
"""Summarize M1 rotation traces and audit cross-layout Condition neighbors."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from audit_m1_student_rotation import ARM, LEG, POLICIES

from supermimic.kinematics.rotations import quat_apply_inverse
from supermimic.sugarv2.dynamic_reference import DT, PLACE
from supermimic.sugarv2.learned_dynamics_data import write_json

PAIRS = np.array([[True, False, False, True], [False, True, True, False]])
LABELS = ("empty", "carry_entry", "carry_alternating", "student_drag")
MAX_ROWS = 300
CLOSE = (0.02, 0.05)


def rms(x, axis=None):
    return np.sqrt(np.mean(np.square(x), axis=axis))


def support(mask):
    flags = (mask[:, None] == PAIRS).all(-1)
    return np.where(flags.any(-1), flags.argmax(-1), -1)


def alternations(contact):
    pair = support(contact)
    cuts = np.r_[0, np.flatnonzero(pair[1:] != pair[:-1]) + 1, len(pair)]
    changes, consecutive, longest = 0, 0, 0
    previous, end = -1, -100
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        if pair[a] < 0 or b - a < 3:
            continue
        if a - end <= 45:
            consecutive += int(previous != pair[a])
            changes += int(previous != pair[a])
        else:
            consecutive = 0
        previous, end = pair[a], b
        longest = max(longest, consecutive)
    return changes, longest


def summarize(trace, policy, ids):
    if not len(ids):
        return None
    group = {key: value[ids] for key, value in trace.items()}
    contact = group["contact"]
    diagonal = support(contact)
    expected = support(group["plan"])
    planned = expected >= 0
    signs = np.sign(group["raw_command"][:, 2])
    reference = group["command"][:, 2]
    raw = group["raw_command"][:, :3]
    valid = group["valid"].astype(bool)
    if not valid.all():
        raise ValueError("Invalid simulator transition inside rotation statistics")
    yaw = group["state"][:, 12]
    differences = group["leg_target"][:, POLICIES.index(policy)] - group["leg_target"][:, 0]
    switches, consecutive = alternations(contact)
    return {
        "frames": [int(group["frame"][0]), int(group["frame"][-1])],
        "steps": len(ids),
        "command_range_rad_s": [float(reference.min()), float(reference.max())],
        "command_mean_rad_s": float(reference.mean()),
        "actual_mean_rad_s": float(yaw.mean()),
        "yaw_rate_rmse_rad_s": float(rms(yaw - reference)),
        "yaw_error_rmse_deg": float(np.rad2deg(rms(group["yaw_error"]))),
        "yaw_error_max_deg": float(np.rad2deg(np.abs(group["yaw_error"]).max())),
        "max_planar_command_m_s": float(np.linalg.norm(group["command"][:, :2], axis=-1).max()),
        "four_contact": float((contact.sum(-1) == 4).mean()),
        "diagonal": float((diagonal >= 0).mean()),
        "planned_diagonal_steps": int(planned.sum()),
        "same_pair_fraction_given_planned": float((diagonal[planned] == expected[planned]).mean())
        if planned.any()
        else None,
        "opposite_pair_fraction_given_planned": (
            float((diagonal[planned] == 1 - expected[planned]).mean()) if planned.any() else None
        ),
        "alternations": switches,
        "longest_alternating_run": consecutive,
        "max_actual_clearance_mm": (1e3 * group["height"].max(0)).tolist(),
        "teacher_leg_target_rmse_rad": float(rms(differences)),
        "lateral_slip_mm_s": float(1e3 * rms(group["slip"][contact])) if contact.any() else None,
        "gate_zero_with_raw_turn_steps": int(
            ((abs(raw[:, 2]) >= 0.2) & (np.abs(reference) < 1e-6)).sum()
        ),
        "reversed_command_steps": int((reference * signs < -1e-6).sum()),
        "command_raw_max_delta": np.abs(group["command"][:, :3] - raw).max(0).tolist(),
        "gate_masked_future_samples": int(group["stopped"][:, 1:].sum()),
    }


def summarize_trial(root, row, contract):
    data = dict(np.load(root / row["file"]))
    turn = (
        contract["turns"][str(row["episode"])]["empty"] if row["condition"] == "A" else row["turn"]
    )
    frame = data["frame"]
    mode = data["gate"][:, PLACE].astype(bool)
    in_window = (frame >= turn["first"]) & (frame <= turn["last"])
    in_window &= ~mode if row["condition"] == "A" else mode
    # Include stationary waits reached inside the selected reference interval.
    ids = np.flatnonzero(in_window & data["valid"].astype(bool))[:MAX_ROWS]
    return row | {
        "evaluated_turn": turn,
        "prefix_seconds": float(ids[0] * DT) if len(ids) else None,
        "all": summarize(data, row["policy"], ids),
        "first_2s": summarize(data, row["policy"], ids[:100]),
        "later": summarize(data, row["policy"], ids[100:]),
    }


def plot_primary(root, output, rows, contract):
    trials = {
        r["policy"]: dict(np.load(root / r["file"]))
        for r in rows
        if r["condition"] == "A" and r["episode"] == 730481
    }
    primary = contract["turns"]["730481"]
    source = trials["student120"]
    windows = {}
    for name, turn in primary.items():
        if name == "lift_end":
            continue
        windows[name] = (max(0, turn["first"] - 32), turn["last"] + 5)

    for figure, y_label in (
        ("yaw", "Yaw rate (rad/s)"),
        ("contact", "Wheel contact"),
        ("leg_height", "Tread clearance (mm)"),
    ):
        nr = {"yaw": 2, "contact": 4, "leg_height": 5}[figure]
        fig, axs = plt.subplots(
            nr, 2, figsize=(12, 2.0 * nr + 1), sharex="col", layout="constrained"
        )
        for col, (name, (lo, hi)) in enumerate(windows.items()):
            axs[0, col].set_title("Empty turn" if name == "empty" else "Loaded turn")
            for policy, d in trials.items():
                k = (d["frame"] >= lo) & (d["frame"] <= hi)
                t = (d["frame"][k] - primary[name]["first"]) * DT
                if figure == "yaw":
                    axs[0, col].plot(t, d["state"][k, 12], label=policy)
                    axs[1, col].plot(t, np.rad2deg(d["yaw_error"][k]), label=policy)
                    if policy == "teacher":
                        axs[0, col].plot(
                            t, d["command"][k, 2], "--", color="black", label="actual input"
                        )
                    axs[0, col].set_ylabel(y_label)
                    axs[1, col].set_ylabel("Yaw error (deg)")
                elif figure == "contact" and policy == "teacher":
                    v = d["plan"][k]
                    axs[0, col].imshow(
                        v.T,
                        aspect="auto",
                        cmap="Greys",
                        vmin=0,
                        vmax=1,
                        origin="lower",
                        extent=(t[0], t[-1], -0.5, 3.5),
                    )
                    axs[0, col].set_ylabel("Reference plan")
                if figure == "contact":
                    ax = axs[1 + POLICIES.index(policy), col]
                    ax.imshow(
                        d["contact"][k].T,
                        aspect="auto",
                        cmap="Greys",
                        vmin=0,
                        vmax=1,
                        origin="lower",
                        extent=(t[0], t[-1], -0.5, 3.5),
                    )
                    ax.set_ylabel(policy)
                if figure == "leg_height" and policy == "student120":
                    for leg in range(4):
                        ax = axs[leg, col]
                        ax.plot(t, 1e3 * d["target_height"][k, 0, leg], label="Teacher target FK")
                        ax.plot(t, 1e3 * d["target_height"][k, 2, leg], label="Student target FK")
                        ax.plot(t, 1e3 * d["height"][k, leg], color="black", label="Actual FK")
                        ax.axhline(0, lw=0.6, color=".55")
                        ax.set_ylabel(contract["wheel_order"][leg].split("_")[0] + " (mm)")
                    axs[4, col].plot(
                        t, rms(d["leg_target"][k, 2] - d["leg_target"][k, 0], axis=1), color="black"
                    )
                    axs[4, col].set_ylabel("Leg target RMSE (rad)")
            if figure == "contact":
                for ax in axs[:, col]:
                    ax.set_yticks(range(4), [x.split("_")[0] for x in contract["wheel_order"]])
            else:
                axs[0, col].legend(fontsize=7, loc="upper right")
                for ax in axs[:, col]:
                    ax.grid(alpha=0.2)
            axs[-1, col].set_xlabel("Reference time from 0.20 rad/s (s)")
        fig.savefig(output / (figure + "_730481.png"), dpi=145)
        plt.close(fig)

    keep = np.zeros(len(source["frame"]), dtype=bool)
    for lo, hi in windows.values():
        keep |= (source["frame"] >= lo) & (source["frame"] <= hi)
    fields = (
        "frame",
        "elapsed",
        "command",
        "raw_command",
        "stopped",
        "gate",
        "contact",
        "plan",
        "height",
        "target_height",
        "leg_target",
        "latent",
        "state",
        "condition",
        "yaw_error",
        "slip",
        "last_action",
        "task",
    )
    np.savez_compressed(output / "same_state_730481.npz", **{k: source[k][keep] for k in fields})
    csv_fields = (
        "frame",
        "elapsed",
        "command",
        "raw_command",
        "yaw_error",
        "contact",
        "plan",
        "height",
        "target_height",
        "leg_target",
        "latent",
        "task",
        "last_action",
    )
    with (output / "same_state_730481.csv").open("w", newline="") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow([*csv_fields, "actual_yaw_rate_rad_s"])
        for i in np.flatnonzero(keep):
            writer.writerow(
                [json.dumps(source[key][i].tolist(), separators=(",", ":")) for key in csv_fields]
                + [float(source["state"][i, 12])]
            )


def swing_probes(root, rows, contract):
    output = {}
    for r in rows:
        if r["condition"] != "A" or r["episode"] != 730481 or r["policy"] != "student120":
            continue
        data = dict(np.load(root / r["file"]))
        frame = data["frame"]
        diag = support(data["plan"])
        onset = (diag >= 0) & (diag != np.r_[-1, diag[:-1]])
        for name in ("empty", "carry"):
            turn = contract["turns"]["730481"][name]
            swings = []
            for start in np.flatnonzero(
                onset & (frame >= turn["first"] - 32) & (frame <= turn["last"])
            ):
                group = diag[start]
                # End at the next planned support-mask change.
                changed = np.flatnonzero(diag[start:] != group)
                end = start + int(changed[0]) if len(changed) else len(frame)
                sl = slice(start, end)
                feet = ~PAIRS[group]
                actual = ~data["contact"][sl][:, feet]
                height = data["height"][sl][:, feet]
                target = data["target_height"][sl][:, :, feet]
                predicted = target - height[:, None, :]
                matches = support(data["contact"][sl])
                swings.append(
                    {
                        "start": int(frame[start]),
                        "last": int(frame[end - 1]),
                        "planned_group": int(group),
                        "expected_swing_actual_peak_mm": (1e3 * height.max(0)).tolist(),
                        "expected_swing_target_fk_mm_teacher_90_120": (
                            1e3 * target.max(0)
                        ).tolist(),
                        "expected_swing_fk_above_current_mm_teacher_90_120": (
                            1e3 * predicted.max(0)
                        ).tolist(),
                        "expected_swing_actual_airborne_fraction": actual.mean(0).tolist(),
                        "actual_correct_group_steps": int((matches == group).sum()),
                        "actual_opposite_group_steps": int((matches == 1 - group).sum()),
                        "leg_rmse_rad": rms(
                            data["leg_target"][sl, 1:] - data["leg_target"][sl, :1], axis=(0, 2)
                        ).tolist(),
                        "yaw_error_start_deg": float(np.rad2deg(data["yaw_error"][start])),
                    }
                )
            entry = np.flatnonzero(frame == turn["first"])[0]
            state = data["state"][entry]
            body_tcp = quat_apply_inverse(
                torch.from_numpy(state[3:7]), torch.from_numpy(state[61:64] - state[:3])
            )
            output[name] = {
                "command_onset": turn["first"],
                "body_height_m": float(state[2]),
                "body_quat_wxyz": state[3:7].tolist(),
                "tcp_world_m": state[61:64].tolist(),
                "tcp_body_m": body_tcp.tolist(),
                "leg_angles_rad": state[13:37][LEG].tolist(),
                "arm_angles_rad": state[13:37][ARM].tolist(),
                "last_motor23": data["last_action"][entry].tolist(),
                "task": data["task"][entry].tolist(),
                "explicit_command": data["command"][entry].tolist(),
                "planned_swings": swings,
            }
    return output


def plot_paired_context(root, output, rows):
    """Compare two observed histories at one reference frame and yaw direction."""
    selected = [r for r in rows if r["episode"] == 730200 and r["condition"] == "C"]
    fig, plot = plt.subplots(2, 2, figsize=(10, 6), sharex="col", layout="constrained")
    for column, source in enumerate(("teacher", "student120")):
        for row in (r for r in selected if r["source"] == source):
            with np.load(root / row["file"]) as trial:
                t = np.arange(min(len(trial["frame"]), MAX_ROWS)) * DT
                n = len(t)
                plot[0, column].plot(t, trial["state"][:n, 12], label=row["policy"])
                plot[1, column].plot(t, np.rad2deg(trial["yaw_error"][:n]))
                if row["policy"] == "teacher":
                    plot[0, column].plot(t, trial["command"][:n, 2], "--", color="black", label="command")
        plot[0, column].set_title(f"Real {source} snapshot at reference frame 890")
        plot[0, column].set_ylabel("Yaw rate (rad/s)")
        plot[0, column].legend()
        plot[1, column].set(xlabel="Control seconds after restore", ylabel="Heading error (deg)")
    for axis in plot.flat:
        axis.grid(alpha=.2)
    fig.savefig(output / "paired_context_730200.png", dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    contract = json.loads((args.physical / "contract.json").read_text())
    trials = json.loads((args.physical / "trials.json").read_text())
    rows = trials["birth"] + trials["paired"]
    write_json(
        args.output / "rotation_metrics.json",
        {
            "trials": [summarize_trial(args.physical, r, contract) for r in rows],
            "missing": trials["missing"],
        },
    )
    write_json(args.output / "swing_probes.json", swing_probes(args.physical, rows, contract))
    plot_primary(args.physical, args.output, rows, contract)
    if 730200 in [r["episode"] for r in trials["paired"]]:
        plot_paired_context(args.physical, args.output, trials["paired"])
    if args.video:
        from render_m1_tracking_comparison import render

        video = args.output / "replay"
        video.mkdir()
        row = next(
            r for r in trials["birth"] if r["episode"] == 730481 and r["policy"] == "student120"
        )
        with np.load(args.physical / row["file"]) as trace:
            np.savez(
                video / "730481.npz", qpos=trace["qpos"], reference_qpos=trace["reference_qpos"]
            )
        shutil.copyfile(args.physical / "birth" / "scene.xml", video / "scene.xml")
        render(video, 730481, fps=20, filename="student120_failure_730481.mp4")


if __name__ == "__main__":
    main()
