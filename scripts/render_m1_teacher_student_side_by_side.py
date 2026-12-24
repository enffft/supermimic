#!/usr/bin/env python3
"""Render complete same-layout Teacher/Best Student side-by-side rollouts."""

import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw


def render_pair(trace_dir, output, episode, frame_stride=4):
    traces = {}
    results = {}
    for policy in ("old_teacher", "old_student"):
        path = trace_dir / f"{policy}_{episode}.npz"
        with np.load(path, allow_pickle=False) as source:
            traces[policy] = {key: source[key] for key in source.files}
        results[policy] = next(
            row
            for row in json.loads((trace_dir / "physical.json").read_text())
            if row["mode"] == policy and row["episode"] == episode
        )

    model = mujoco.MjModel.from_xml_path(str(trace_dir / "scene.xml"))
    data = mujoco.MjData(model)
    model.vis.global_.offwidth = 640
    model.vis.global_.offheight = 400
    cameras = []
    for _ in range(2):
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.distance = 2.2
        camera.elevation = -30
        camera.azimuth = 135
        cameras.append(camera)
    option = mujoco.MjvOption()
    option.geomgroup[3] = False

    lengths = {policy: len(trace["qpos"]) for policy, trace in traces.items()}
    total_frames = (max(lengths.values()) + frame_stride - 1) // frame_stride
    label = (
        "both_success"
        if all(results[p]["success"] for p in results)
        else "teacher_success_student_failure"
    )
    video = output / f"episode_{episode}_{label}.mp4"
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "1280x400",
            "-framerate",
            "25",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        with mujoco.Renderer(model, height=400, width=640) as renderer:
            for output_index in range(total_frames):
                image = Image.new("RGB", (1280, 400))
                for column, policy in enumerate(("old_teacher", "old_student")):
                    trace = traces[policy]
                    index = min(output_index * frame_stride, len(trace["qpos"]) - 1)
                    data.qpos[:] = trace["qpos"][index]
                    data.qvel[:] = 0.0
                    mujoco.mj_forward(model, data)
                    camera = cameras[column]
                    current_state = trace["state"][index]
                    camera.lookat[:] = (current_state[:3] + current_state[64:67]) / 2
                    camera.lookat[2] = 0.30
                    renderer.update_scene(data, camera=camera, scene_option=option)
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                    image.paste(Image.fromarray(renderer.render()), (column * 640, 0))

                    draw = ImageDraw.Draw(image)
                    title = "Teacher C" if policy == "old_teacher" else "Student Best5220"
                    status = "SUCCESS" if results[policy]["success"] else "FAILED"
                    placements = results[policy]["placements"]
                    current_time = index / 50
                    banner = (
                        f"{title} | {status} | placements={placements} | "
                        f"sim_time={current_time:.1f}s"
                    )
                    draw.rectangle((column * 640, 0, column * 640 + 640, 34), fill=(18, 18, 18))
                    draw.text((column * 640 + 10, 9), banner, fill=(255, 255, 255))
                encoder.stdin.write(np.asarray(image).tobytes())
    finally:
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed while rendering episode {episode}")
    return {
        "episode": episode,
        "video": str(video),
        "frame_stride": frame_stride,
        "sim_hz": 50,
        "teacher": results["old_teacher"],
        "student": results["old_student"],
        "same_reference_trace_source": str(trace_dir),
    }


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    reports = [
        render_pair(args.trace_dir, args.output, episode, args.frame_stride)
        for episode in args.episodes
    ]
    (args.output / "videos.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+", default=[741, 789])
    parser.add_argument("--frame-stride", type=int, default=4)
    main(parser.parse_args())
