#!/usr/bin/env python3
"""Render an event-aligned reference handoff in three MuJoCo panels."""

import argparse
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from summarize_m1_reference_structure import DT, GROUPS, load_clip
from tools.ball_collection.viewer import Playback


def video(run, out, episode):
    roots = {"A": run / "baseline/A", "B": run / "paired/B", "C": run / "paired/C"}
    cases = {k: json.loads((root / f"{episode}.json").read_text()) for k, root in roots.items()}
    if any(not case["generated"] for case in cases.values()):
        raise ValueError(f"Layout {episode} has incomplete kinematic output")
    playback = Playback(roots["A"] / str(episode), lightweight=True, follow_heading=True)
    models = {k: load_clip(root, episode) for k, root in roots.items()}
    windows = {}
    for k, row in cases.items():
        first, second = map(str, row["task_order"][:2])
        begin = row["events"][first]["retract_end"]
        end = row["events"][second]["safe_lift"]
        windows[k] = begin, end
    width, height, info, fps = 520, 320, 40, 16
    first = -3.2
    last = max((end-begin)*DT for begin, end in windows.values())
    path = out / f"layout_{episode}_handoff.mp4"
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{3*width}x{height+info}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
           "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    labels = {"A": "A  Legacy", "B": "B  Aligned navigation", "C": "C  Aligned + causal gait"}
    headings = dict.fromkeys(GROUPS)
    azimuth = dict.fromkeys(GROUPS, float(playback.camera.azimuth))
    try:
        with mujoco.Renderer(playback.robot.model, height=height, width=width) as renderer:
            for moment in np.arange(first, last, 1/fps):
                surface = Image.new("RGB", (3*width, height+info))
                draw = ImageDraw.Draw(surface)
                for i, group in enumerate(GROUPS):
                    begin, end = windows[group]
                    clip = models[group]
                    frame = int(np.clip(begin + round(moment/DT), 0, end))
                    playback.clip, playback.time = clip, clip["time"]
                    playback.seek(frame)
                    playback.camera_heading = headings[group]
                    playback.camera.azimuth = azimuth[group]
                    playback.apply()
                    headings[group] = playback.camera_heading
                    azimuth[group] = playback.camera.azimuth
                    renderer.update_scene(playback.robot.data, camera=playback.camera, scene_option=playback.option)
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                    surface.paste(Image.fromarray(renderer.render()), (i*width, info))
                    stance = "".join("1" if x else "0" for x in clip["contact_mask"][frame])
                    quality = "" if cases[group]["accepted"] else "  [audit rejected]"
                    draw.text((i*width+8, 4), labels[group] + quality, fill="white")
                    draw.text((i*width+8, 21), f"{(frame-begin)*DT:+.2f} s   {clip['task_phase'][frame]}   stance {stance}",
                              fill="white")
                encoder.stdin.write(np.asarray(surface).tobytes())
    finally:
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"FFmpeg could not write {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+", default=[588, 387])
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    for episode in args.episodes:
        video(args.run, args.output, episode)
