#!/usr/bin/env python3
"""Render representative local latent-audit traces and physical metrics."""

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from supermimic.sugarv2.ball_teacher import Q, TCP
from supermimic.sugarv2.learned_dynamics import LEGS

DT = 1 / 50
POLICIES = ("student", "oracle_motion", "old_teacher", "new_teacher")
COLORS = {"student": "#b45f2a", "oracle_motion": "#167c8c",
          "old_teacher": "#3f4f9d", "new_teacher": "#7b3f98"}


def trace_path(root, result):
    return root / "takeovers" / result["trace"]


def load_trace(root, result):
    with np.load(trace_path(root, result), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def plot_segment(root, output, selected):
    traces = {row["policy"]: load_trace(root, row) for row in selected}
    fig, axes = plt.subplots(5, 1, figsize=(11, 12), sharex=True, layout="constrained")
    for policy, trace in traces.items():
        time = np.arange(len(trace["frame"])) * DT
        color = COLORS[policy]
        axes[0].plot(time, trace["wheel_clearance"] * 1000, color=color, label=policy)
        contact = trace["wheel_contact"].astype(float) + np.arange(4)[None, :] * 1.2
        axes[1].plot(time, contact, color=color, lw=1)
        axes[2].plot(time, trace["yaw_rate"], color=color, label=policy)
        axes[2].plot(time, trace["reference"][..., 72 + 2], color=color, ls=":", alpha=.55)
        latent_gap = np.sqrt(np.mean((trace["student_latent"] - trace["teacher_latent"]) ** 2, axis=-1))
        actual_legs = trace["state"][:, Q][:, list(LEGS)]
        target_legs = trace["motion"][:, list(LEGS)]
        leg_error = np.sqrt(np.mean((target_legs - actual_legs) ** 2, axis=-1))
        axes[3].plot(time, latent_gap, color=color, label=f"{policy} latent gap")
        axes[3].plot(time, leg_error, color=color, ls="--", label=f"{policy} leg target error")
        axes[4].plot(time, trace["tcp_ball_distance"] * 1000, color=color, label=policy)
    axes[0].set_ylabel("Wheel clearance (mm)")
    axes[1].set_ylabel("Contact state")
    axes[2].set_ylabel("Yaw rate (rad/s)")
    axes[3].set_ylabel("Latent / leg error")
    axes[4].set_ylabel("TCP-ball (mm)")
    axes[4].set_xlabel("Physical time after shared snapshot (s)")
    axes[1].set_yticks([0, 1, 2, 3], ["FAR", "FBL", "RAR", "RBL"])
    for axis in axes:
        axis.grid(alpha=.2)
    axes[0].legend(ncol=4)
    axes[2].legend(ncol=4)
    axes[3].legend(ncol=2, fontsize=8)
    title = f"episode {selected[0]['episode']} {selected[0]['label']} snapshot {selected[0]['snapshot_id']}"
    fig.suptitle(title)
    path = output / (title.replace(" ", "_") + ".png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def render_video(root, output, selected):
    traces = {row["policy"]: load_trace(root, row) for row in selected}
    scene = root / "takeovers/scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    model.vis.global_.offwidth = 640
    model.vis.global_.offheight = 400
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance = 2.2
    camera.elevation = -28
    camera.azimuth = 135
    renderer = mujoco.Renderer(model, height=400, width=640)
    title = f"episode_{selected[0]['episode']}_{selected[0]['label']}_snapshot_{selected[0]['snapshot_id']}"
    path = output / f"{title}.mp4"
    encoder = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo",
         "-pixel_format", "rgb24", "-video_size", f"{640 * len(traces)}x400",
         "-framerate", "25", "-i", "-", "-c:v", "libx264", "-crf", "21",
         "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE,
    )
    try:
        with renderer:
            length = max(len(trace["qpos"]) for trace in traces.values())
            for step in range(0, length, 2):
                image = Image.new("RGB", (640 * len(traces), 400))
                for column, (policy, trace) in enumerate(traces.items()):
                    index = min(step, len(trace["qpos"]) - 1)
                    data.qpos[:] = trace["qpos"][index]
                    data.qvel[:] = trace["qvel"][index]
                    mujoco.mj_forward(model, data)
                    state = trace["state"][index]
                    camera.lookat[:] = (state[:3] + state[TCP]) / 2
                    camera.lookat[2] = .30
                    renderer.update_scene(data, camera=camera)
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                    image.paste(Image.fromarray(renderer.render()), (column * 640, 0))
                    draw = ImageDraw.Draw(image)
                    draw.rectangle((column * 640, 0, column * 640 + 640, 34), fill=(18, 18, 18))
                    draw.text((column * 640 + 10, 9), f"{policy} | t={step * DT:.2f}s", fill="white")
                encoder.stdin.write(np.asarray(image).tobytes())
    finally:
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {path}")
    return path


def choose(rows):
    groups = {}
    for row in rows:
        key = (row["pair"], row["label"])
        groups.setdefault(key, {})[row["policy"]] = row
    selected = []
    for key in (("new", "turn_start"), ("new", "turn_deviation"), ("old", "pregrasp_deviation")):
        if key in groups and all(policy in groups[key] for policy in POLICIES):
            selected.append([groups[key][policy] for policy in POLICIES])
    return selected


def main(args):
    root = args.audit
    output = root / "visuals"
    output.mkdir(exist_ok=True)
    rows = json.loads((root / "takeovers/results.json").read_text())
    manifest = []
    for selected in choose(rows):
        plot = plot_segment(root, output, selected)
        video = render_video(root, output, selected)
        manifest.append({"pair": selected[0]["pair"], "episode": selected[0]["episode"],
                         "label": selected[0]["label"], "snapshot_id": selected[0]["snapshot_id"],
                         "plot": str(plot), "video": str(video)})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    main(parser.parse_args())
