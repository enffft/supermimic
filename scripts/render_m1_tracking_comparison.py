"""Render a synchronized reference pose and actual closed-loop M1 replay."""

import argparse
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from supermimic.sugarv2.command_latent_data import assets
from supermimic.sugarv2.command_latent_rollout import balanced_layouts, physical_evaluate
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.tracking_model_train import evaluation_actor


def render(output, episode, fps=30, *, filename="reference_vs_physical.mp4"):
    trace = np.load(output / f"{episode:04d}.npz")
    model = mujoco.MjModel.from_xml_path(str(output / "scene.xml"))
    model.mat_reflectance[:] = 0
    width, height, label_height = 800, 500, 40
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    data = mujoco.MjData(model)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = False
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    indices = (np.arange(int(np.ceil(len(trace["qpos"]) / 50 * fps))) * 50 / fps).astype(int)
    indices = np.minimum(indices, len(trace["qpos"]) - 1)
    target = output / filename
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{2 * width}x{height + label_height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]
    encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    reference = trace["reference_qpos"]
    actual = trace["qpos"]
    camera = mujoco.MjvCamera()
    w, x, y, z = reference[:, 3:7].T
    heading = np.unwrap(np.arctan2(2 * (w*z + x*y), 1 - 2*(y*y + z*z)))
    azimuth = np.degrees(heading[0]) + 120
    camera.elevation, camera.distance = -27, 2.2
    midpoint = (reference[0, :3] + actual[0, :3]) / 2
    try:
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            for i in indices:
                center = (reference[i, :3] + actual[i, :3]) / 2
                midpoint = 0.93 * midpoint + 0.07 * center
                azimuth = .94 * azimuth + .06 * (np.degrees(heading[i]) + 120)
                camera.azimuth = azimuth
                camera.lookat[:] = midpoint
                camera.lookat[2] = 0.28
                image = Image.new("RGB", (2 * width, height + label_height), "white")
                draw = ImageDraw.Draw(image)
                for col, (label, pose) in enumerate(
                    (("Reference robot", reference[i]), ("Actual MuJoCo - closed loop", actual[i]))
                ):
                    data.qpos[:] = pose
                    data.qvel[:] = 0
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera=camera, scene_option=opt)
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                    image.paste(Image.fromarray(renderer.render()), (col * width, label_height))
                    draw.text(
                        (col * width + 12, 8),
                        f"{label}  |  {i / 50:.2f}s",
                        font=font,
                        fill="#202020",
                    )
                encoder.stdin.write(np.asarray(image).tobytes())
    finally:
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("Video encoding failed")
    return {
        "video": str(target),
        "fps": fps,
        "rendered_frames": len(indices),
        "physical_frames": len(actual),
        "reference_clock": "actual control-time reference frame",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controller", "clean", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--episode-id", type=int, default=588)
    parser.add_argument("--cpus", type=int, nargs="+", default=[0, 2])
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    original = assets(args.controller)
    case = next(
        row
        for row in balanced_layouts(args.clean, "validation", None, 731)
        if row["episode_id"] == args.episode_id
    )
    actor = evaluation_actor(
        SimpleNamespace(
            controller=args.controller, checkpoint=args.checkpoint, device="cpu", cpus=args.cpus
        ),
        original,
        case,
        args.output,
    )
    metrics = physical_evaluate(
        original,
        actor,
        None,
        [case],
        args.cpus,
        args.output,
        11100,
        video=True,
        traces=True,
        reference_gripper=True,
    )[0]
    write_json(
        args.output / "video_metrics.json",
        {
            "checkpoint": str(args.checkpoint),
            "metrics": metrics,
            **render(args.output, args.episode_id),
        },
    )


if __name__ == "__main__":
    main()
