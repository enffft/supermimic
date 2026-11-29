"""Render the saved physical rollout of the M1 ball actor."""

import argparse
from pathlib import Path
import subprocess

import mujoco
import numpy as np


def render(run_dir, rollout, output, episode=None):
    model = mujoco.MjModel.from_binary_path(str(run_dir / "scene.mjb"))
    data = mujoco.MjData(model)
    suffix = f"_{episode}" if episode else ""
    with np.load(run_dir / f"{rollout}_rollout{suffix}.npz", allow_pickle=False) as recording:
        poses = recording["qpos"][::2]
        fps = 1. / (2. * float(recording["dt"]))
    width, height = 640, 480
    robot = model.body("robot/BASE_LINK").id
    balls = [body for body in range(model.nbody) if model.body(body).name.endswith("/ball")]
    basket = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "basket")
    camera = mujoco.MjvCamera()
    camera.distance = 2.05
    camera.elevation = -30.
    data.qpos[:] = poses[0]
    mujoco.mj_forward(model, data)
    anchor = basket if len(balls) > 1 else balls[0]
    ball_direction = data.xpos[anchor, :2] - data.xpos[robot, :2]
    camera.azimuth = np.degrees(np.arctan2(ball_direction[1], ball_direction[0])) + 130.
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
        "-pixel_format", "rgb24", "-video_size", f"{width}x{height}", "-framerate", str(fps),
        "-i", "pipe:0", "-an", "-threads", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output),
    ]
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin as stream:
                for pose in poses:
                    data.qpos[:] = pose
                    mujoco.mj_forward(model, data)
                    camera.lookat[:] = .62 * data.xpos[robot] + .38 * data.xpos[anchor]
                    camera.lookat[2] += .25
                    renderer.update_scene(data, camera=camera)
                    stream.write(renderer.render().tobytes())
            if encoder.wait():
                raise RuntimeError(f"ffmpeg failed while encoding {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--rollout", choices=("reference", "teacher", "student"), default="student")
    parser.add_argument("--episode", help="Render a specific multi-ball episode ID.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.run_dir, args.rollout, args.output, args.episode)


if __name__ == "__main__":
    main()
