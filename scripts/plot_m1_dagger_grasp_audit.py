#!/usr/bin/env python3
"""Plot physical capture windows and render a paired MuJoCo diagnostic clip."""

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np


def export_tables(trace_dir, output):
    physical = json.loads((trace_dir / "physical.json").read_text())
    failures = []
    for result in physical:
        if result["success"]:
            continue
        attempt = result["attempts"][-1]
        reason = result["reason"]
        if reason == "grasp_end_timeout":
            if not attempt["radial_steps"]:
                reason = "distance_never_le_45mm"
            elif not attempt["radial_gap_steps"]:
                reason = "local_x_outside_gap"
            elif not attempt["eligible_overlap_steps"]:
                reason = "no_jaw_closure_overlap"
            else:
                reason = "capture_or_hold_failure"
        with np.load(trace_dir / f"{result['mode']}_{result['episode_id']}.npz") as trace:
            reference_jaw = trace["teacher_jaw"]
            can_capture = (
                (trace["gate"][:, 6] == attempt["target"])
                & trace["eligible"]
                & ~trace["gate"][:, 9].astype(bool)
                & trace["radial"]
                & (np.abs(trace["local"][:, 0]) <= np.maximum(trace["actual_jaw"], reference_jaw))
                & (reference_jaw < 0.03)
            )
        failures.append(
            dict(
                mode=result["mode"],
                episode=result["episode_id"],
                ball=attempt["target"] + 1,
                reason=reason,
                **attempt,
                same_state_reference_jaw_eligible_steps=int(can_capture.sum()),
            )
        )

    replay = json.loads((trace_dir / "replay.json").read_text())
    stages = []
    for name in ("best", "final"):
        ring_size = sum(row["ring"] for row in replay[name]["phases"])
        for row in replay[name]["phases"]:
            action, latent, jaw = row[f"loss_{name}"]
            stages.append(
                dict(
                    checkpoint=name,
                    phase=row["phase"],
                    collected=row["collected"],
                    ring_count=row["ring"],
                    ring_fraction=row["ring"] / ring_size,
                    recent_count=row["recent"],
                    expected_sample_fraction=row["expected_sample_fraction"],
                    action_loss=action,
                    latent_loss=latent,
                    jaw_loss=jaw,
                )
            )
    for file, rows in (
        ("failure_classification.csv", failures),
        ("phase_distribution.csv", stages),
    ):
        with (output / file).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    export_tables(args.trace_dir, args.output)
    for episode, target in ((352, 1), (541, 0), (789, 0)):
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
        for mode, color in (
            ("teacher", "#555555"),
            ("best", "#16827a"),
            ("final", "#d05b35"),
            ("best_oracle", "#365c9c"),
            ("final_oracle", "#9b62b2"),
        ):
            data = np.load(args.trace_dir / f"{mode}_{episode}.npz")
            mask = (data["gate"][:, 6] == target) & data["eligible"]
            close = np.flatnonzero(mask & (data["teacher_jaw"] < 0.03))
            if not len(close):
                continue
            t0 = close[0]
            ids = np.arange(max(0, t0 - 50), min(len(mask), t0 + 300))
            t = (ids - t0) / 50
            axes[0].plot(t, data["distance"][ids] * 1000, label=mode, color=color)
            axes[1].plot(t, data["executed_jaw"][ids] * 1000, color=color, label=mode)
            axes[1].plot(t, data["actual_jaw"][ids] * 1000, color=color, ls=":", alpha=0.7)
            axes[2].plot(t, data["local"][ids, 0] * 1000, color=color, label=mode)
            # Retain numeric windows including full physical and task state.
            np.savez_compressed(
                args.output / f"window_{mode}_{episode}_ball{target + 1}.npz",
                time_s=t,
                **{k: data[k][ids] for k in data.files},
            )
        axes[0].axhline(45, color="black", ls="--", lw=1)
        axes[1].axhline(30, color="black", ls="--", lw=1)
        for ax, label in zip(axes, ("TCP to ball (mm)", "Jaw slide (mm)", "Ball local X (mm)")):
            ax.set_ylabel(label)
            ax.axvline(0, color="#888888", ls=":")
            ax.grid(alpha=0.2)
        axes[0].legend(ncol=2)
        axes[-1].set_xlabel("Time from reference jaw crossing 30 mm (s)")
        fig.suptitle(
            f"Validation {episode}, ball {target + 1} — solid command, dotted measured jaw"
        )
        fig.savefig(args.output / f"grasp_{episode}_ball{target + 1}.png", dpi=160)
        plt.close(fig)
    # A physically recorded 5-second paired close-up, aligned at reference
    # closure (independent trajectories, no claim of identical later state).
    model = mujoco.MjModel.from_xml_path(str(args.trace_dir / "scene.xml"))
    model.mat_reflectance[:] = 0
    model.vis.global_.offwidth = 640
    model.vis.global_.offheight = 400
    data = mujoco.MjData(model)
    traces = [np.load(args.trace_dir / f"{mode}_352.npz") for mode in ("best", "best_oracle")]
    starts = [
        np.flatnonzero((ep["gate"][:, 6] == 1) & ep["eligible"] & (ep["teacher_jaw"] < 0.03))[0]
        for ep in traces
    ]
    camera = mujoco.MjvCamera()
    camera.elevation = -30
    camera.distance = 2.0
    camera.azimuth = 135
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = False
    output = args.output / "352_second_ball_best_vs_oracle.mp4"
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x400",
            "-r",
            "25",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            str(output),
        ],
        stdin=subprocess.PIPE,
    )
    from PIL import Image, ImageDraw

    try:
        with mujoco.Renderer(model, height=400, width=640) as renderer:
            for offset in range(-50, 200, 2):
                image = Image.new("RGB", (1280, 400))
                for i, (ep, start, label) in enumerate(
                    zip(traces, starts, ("Best / own jaw", "Best / oracle jaw"), strict=True)
                ):
                    idx = min(max(0, start + offset), len(ep["qpos"]) - 1)
                    data.qpos[:] = ep["qpos"][idx]
                    data.qvel[:] = 0
                    mujoco.mj_forward(model, data)
                    camera.lookat[:] = (ep["state"][start, 64:67] + ep["qpos"][start, :3]) * 0.5
                    camera.lookat[2] = 0.30
                    delta = ep["state"][start, 64:66] - ep["qpos"][start, :2]
                    camera.azimuth = np.degrees(np.arctan2(delta[1], delta[0])) + 90
                    renderer.update_scene(data, camera=camera, scene_option=opt)
                    image.paste(Image.fromarray(renderer.render()), (i * 640, 0))
                    ImageDraw.Draw(image).text((i * 640 + 10, 10), label, fill="white")
                encoder.stdin.write(np.asarray(image).tobytes())
    finally:
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main()
