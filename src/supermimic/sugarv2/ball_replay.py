"""Render the saved physical rollout of the M1 ball actor."""

import argparse
import subprocess
from pathlib import Path

import mujoco
import numpy as np


def encoder_command(output, width, height, fps):
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
        "-pixel_format", "rgb24", "-video_size", f"{width}x{height}", "-framerate", str(fps),
        "-i", "pipe:0", "-an", "-threads", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output),
    ]


def render(run_dir, rollout, output, episode=None, *, anchor_geom=None):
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
    if anchor_geom is None:
        anchor = basket if len(balls) > 1 else balls[0]
        anchor_position = data.xpos[anchor]
    else:
        anchor_position = data.geom_xpos[model.geom(anchor_geom).id]
        camera.distance = 2.35
    ball_direction = anchor_position[:2] - data.xpos[robot, :2]
    camera.azimuth = np.degrees(np.arctan2(ball_direction[1], ball_direction[0])) + 130.
    command = encoder_command(output, width, height, fps)
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin as stream:
                for pose in poses:
                    data.qpos[:] = pose
                    mujoco.mj_forward(model, data)
                    root_position = data.xpos[robot]
                    if anchor_geom is None:
                        camera.lookat[:] = .62 * root_position + .38 * anchor_position
                    else:
                        offset = anchor_position - root_position
                        camera.lookat[:] = root_position + offset * min(.38, .30 / max(np.linalg.norm(offset), 1e-6))
                    camera.lookat[2] += .25
                    renderer.update_scene(data, camera=camera)
                    stream.write(renderer.render().tobytes())
            if encoder.wait():
                raise RuntimeError(f"ffmpeg failed while encoding {output}")


def render_hierarchical(xml, trace, output):
    from PIL import Image, ImageDraw

    from supermimic.sugarv2.ball_reference import EVENTS, PHASES

    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    with np.load(trace, allow_pickle=False) as archive:
        samples = {key: archive[key][::2] for key in archive.files if archive[key].ndim}
        dt = float(archive["dt"])
        episode = str(archive["episode"])
        source = str(archive["command_source"]) if "command_source" in archive.files else "planner"
    width, height, hud = 480, 360, 190
    robot = model.jnt_qposadr[model.body_jntadr[model.body("robot/BASE_LINK").id]]
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation = 135., -30.
    text = (225, 234, 239)
    matrix = np.eye(3).reshape(-1)
    colors = (np.array([.2, .8, 1., 1.], dtype=np.float32), np.array([1., .48, .14, 1.], dtype=np.float32))
    command = encoder_command(output, 2 * width, height + hud, 1. / (2. * dt))
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin as stream:
                for i in range(len(samples["qpos"])):
                    actual, reference = samples["qpos"][i], samples["reference_qpos"][i]
                    a, r = actual[robot:robot + 3], reference[robot:robot + 3]
                    camera.lookat[:] = .5 * (a + r)
                    camera.lookat[2] += .12
                    camera.distance = 2.1 + np.linalg.norm(a - r)
                    frame = Image.new("RGB", (2 * width, height + hud), (20, 27, 34))
                    for j, (pose, tcp) in enumerate(zip((actual, reference),
                                                        (samples["tcp"][i], samples["reference_tcp"][i]))):
                        data.qpos[:] = pose
                        mujoco.mj_forward(model, data)
                        renderer.update_scene(data, camera=camera)
                        geom = renderer.scene.geoms[renderer.scene.ngeom]
                        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .018),
                                            tcp, matrix, colors[j])
                        renderer.scene.ngeom += 1
                        frame.paste(Image.fromarray(renderer.render()), (j * width, 0))
                    draw = ImageDraw.Draw(frame)
                    draw.text((10, 10), "Actual robot / TCP", fill=tuple((colors[0][:3] * 255).astype(int)))
                    draw.text((width + 10, 10), "Reference robot / TCP", fill=tuple((colors[1][:3] * 255).astype(int)))
                    event = samples["event"][i]
                    wait = EVENTS[event] if event >= 0 else "-"
                    elapsed = samples["elapsed"][i]
                    progress = samples["progress"][i]
                    phase = PHASES[samples["phase"][i]]
                    left, right = samples["contacts"][i].astype(int)
                    draw.text((10, height + 8), f"{episode}    time {elapsed:5.2f} s    "
                              f"ref {progress * dt:5.2f} s / frame {progress:.1f}    rate {samples['rate'][i]:.2f}    "
                              f"{phase}    wait {wait}    fingers {left}/{right}    stable {int(samples['stable'][i])}",
                              fill=text)
                    if "goal_mode" in samples:
                        goal = "basket" if samples["goal_mode"][i] else "ball"
                        force = samples["assist_force"][i]
                        draw.text((10, height + 26), f"Goal {goal}    Hold force {force:.2f} N", fill=text)
                    for row, (name, section) in enumerate((
                        ("vx vy yaw rate (m/s, rad/s)", slice(0, 3)),
                        ("height roll pitch (m, rad)", slice(3, 6)),
                        ("TCP xyz (m)", slice(6, 9)), ("TCP orientation (6D)", slice(9, 15)),
                        ("jaw per finger (m)", slice(15, 16)),
                    )):
                        y = height + 69 + 20 * row
                        draw.text((10, y), name, fill=text)
                        for x, key in ((205, "command"), (540, "motion")):
                            draw.text((x, y), "  ".join(f"{v:+.3f}" for v in samples[key][i, section]), fill=text)
                    draw.text((205, height + 48), f"Issued command ({source})", fill=text)
                    draw.text((540, height + 48), "Measured execution", fill=text)
                    stream.write(frame.tobytes())
            if encoder.wait():
                raise RuntimeError(f"ffmpeg failed while encoding {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path)
    source.add_argument("--trace", type=Path, help="Hierarchical evaluation recording")
    parser.add_argument("--scene", type=Path, help="Physical XML used by a hierarchical recording")
    parser.add_argument("--rollout", choices=("reference", "teacher", "student"), default="student")
    parser.add_argument("--episode", help="Render a specific multi-ball episode ID.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.trace:
        if args.scene is None:
            parser.error("--trace requires --scene")
        render_hierarchical(args.scene, args.trace, args.output)
    else:
        render(args.run_dir, args.rollout, args.output, args.episode)


if __name__ == "__main__":
    main()
