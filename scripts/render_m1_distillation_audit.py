#!/usr/bin/env python3
"""Render and quantify representative held-ball release windows."""

import argparse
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
from PIL import Image, ImageDraw


def main(trace_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    evidence = []
    for episode in (741, 82):
        traces = {}
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
        for mode, color in (
            ("new_teacher", "#555555"),
            ("old_student", "#16827a"),
            ("new_student", "#cf5936"),
            ("new_oracle", "#355d9a"),
        ):
            with np.load(trace_dir / f"{mode}_{episode}.npz") as source:
                ep = {k: source[k] for k in source.files}
            first = ep["gate"][:, 6] == 0
            active = ep["gate"][:, 9].astype(bool)
            opened = np.flatnonzero(first & active & (ep["motion"][:, -1] >= 0.03))
            released = np.flatnonzero(first & (ep["assist"][:, 2] | ep["assist"][:, 3]))
            if not len(opened) or not len(released):
                continue
            start, end = int(opened[0]), int(released[0])
            ids = np.arange(max(0, start - 250), min(len(first), start + 70))
            xy = np.linalg.norm(ep["state"][:, :2] - ep["reference"][:, :2], axis=-1)
            tcp = np.linalg.norm(ep["state"][:, 61:64] - ep["reference"][:, 61:64], axis=-1)
            time = (ids - start) / 50
            axes[0].plot(time, tcp[ids] * 1000, label=mode, color=color)
            axes[1].plot(time, ep["basket_margin"][ids].min(-1) * 1000, color=color)
            axes[2].plot(time, ep["motion"][ids, -1] * 1000, color=color)
            axes[2].plot(time, ep["new_teacher"][ids, -1] * 1000, color=color, ls=":", alpha=0.6)
            cap = np.flatnonzero(first & ep["assist"][:, 0])
            bad = np.flatnonzero(first & active & ((tcp > 0.1) | (xy > 0.1)))
            evidence.append(
                {
                    "episode": episode,
                    "mode": mode,
                    "first_significant_deviation_s": float(bad[0] / 50) if len(bad) else None,
                    "opening_s": start / 50,
                    "release_or_drop_s": end / 50,
                    "opening_frame": int(ep["frame"][start]),
                    "reference_release_frame": int(ep["release_frame"][end]),
                    "end_frame": int(ep["frame"][end]),
                    "basket_margin_mm": (ep["basket_margin"][end] * 1000).tolist(),
                    "rim_margin_mm": float(ep["rim_margin"][end] * 1000),
                    "tcp_error_mm": float(tcp[end] * 1000),
                    "xy_error_mm": float(xy[end] * 1000),
                    "own_jaw_mm": float(ep["motion"][end, -1] * 1000),
                    "teacher_jaw_mm": float(ep["new_teacher"][end, -1] * 1000),
                    "actual_jaw_mm": float(ep["actual_jaw"][end] * 1000),
                    "opening_counter_before_step": int(ep["gate"][end, 8]),
                    "legal_release": bool(ep["legal_release"][end]),
                    "drop": bool(ep["assist"][end, 3]),
                    "anchor_mm": (ep["anchor"][min(cap[0] + 1, len(first) - 1)] * 1000).tolist()
                    if len(cap)
                    else None,
                }
            )
            np.savez_compressed(
                output / f"window_{mode}_{episode}.npz",
                time_s=time,
                **{k: v[ids] for k, v in ep.items()},
            )
            traces[mode] = (ep, start)
        axes[1].axhline(0, color="black", ls="--", lw=1)
        axes[2].axhline(30, color="black", ls="--", lw=1)
        axes[0].legend(ncol=2)
        for ax, label in zip(
            axes, ("TCP reference error (mm)", "Min basket margin (mm)", "Jaw command (mm)")
        ):
            ax.set_ylabel(label)
            ax.axvline(0, color="gray", ls=":")
            ax.grid(alpha=0.2)
        axes[-1].set_xlabel("Time relative to first held-ball opening (s)")
        fig.suptitle(f"Validation {episode}, ball 1. Dotted jaw = reference")
        fig.savefig(output / f"release_{episode}.png", dpi=160)
        plt.close(fig)
        if episode == 741:
            model = mujoco.MjModel.from_xml_path(str(trace_dir / "scene.xml"))
            model.vis.global_.offwidth = 640
            model.vis.global_.offheight = 400
            data = mujoco.MjData(model)
            camera = mujoco.MjvCamera()
            camera.elevation = -34
            camera.distance = 2.1
            opt = mujoco.MjvOption()
            opt.geomgroup[3] = False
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
                    str(output / "741_release.mp4"),
                ],
                stdin=subprocess.PIPE,
            )
            try:
                with mujoco.Renderer(model, height=400, width=640) as renderer:
                    for offset in range(-200, 50, 2):
                        image = Image.new("RGB", (1280, 400))
                        for col, mode in enumerate(("new_teacher", "new_student")):
                            ep, start = traces[mode]
                            i = min(max(0, start + offset), len(ep["qpos"]) - 1)
                            data.qpos[:] = ep["qpos"][i]
                            data.qvel[:] = 0
                            mujoco.mj_forward(model, data)
                            camera.lookat[:] = (
                                ep["qpos"][start, :3] + ep["state"][start, 64:67]
                            ) / 2
                            camera.lookat[2] = 0.30
                            delta = ep["state"][start, 64:66] - ep["qpos"][start, :2]
                            camera.azimuth = np.degrees(np.arctan2(delta[1], delta[0])) + 90
                            renderer.update_scene(data, camera=camera, scene_option=opt)
                            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                            image.paste(Image.fromarray(renderer.render()), (col * 640, 0))
                            ImageDraw.Draw(image).text((col * 640 + 10, 10), mode, fill="white")
                        encoder.stdin.write(np.asarray(image).tobytes())
            finally:
                encoder.stdin.close()
                if encoder.wait() != 0:
                    raise RuntimeError("Video encoding failed")
    (output / "release_evidence.json").write_text(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    main(args.trace_dir, args.output)
