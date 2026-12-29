"""Three-column playback of the expert, stock V9 and stock-tested HAD policy."""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from tools.go2w_motion.viewer import Playback, camera_setup
from tools.go2w_reference.render_reference_tracking import HEIGHT, WIDTH, caption, panel

from .evaluate import fixed_name
from .reference_tracking import command_key


def load(path):
    with np.load(path / "telemetry.npz", allow_pickle=False) as data:
        return dict(data)


def policy_clip(record, name, key):
    select = (
        record["case_names"] == name
        if "case_names" in record
        else (np.isclose(record["speeds"], key[1] / 100))
    )
    hits = np.flatnonzero(select)
    if not len(hits):
        raise ValueError(f"Missing evaluation case {name}")
    lane = hits[0]
    return {k: record[k][:, lane] for k in ("pose", "command", "velocity", "contact", "lift")}, int(
        record["ends"][lane]
    )


def align(poses):
    initial = Rotation.from_quat(poses[:1, 3:7], scalar_first=True).as_euler("xyz")[0, 2]
    heading = Rotation.from_euler("z", -initial)
    poses = poses.copy()
    poses[:, :2] -= poses[0, :2].copy()
    poses[:, :3] = heading.apply(poses[:, :3])
    q = Rotation.from_quat(poses[:, 3:7], scalar_first=True)
    poses[:, 3:7] = (heading * q).as_quat(scalar_first=True)
    return poses


def render(args):
    baseline, native = load(args.v9), load(args.had)
    dt = float(native["dt"])
    if not np.isclose(dt, baseline["dt"]):
        raise ValueError("Playback control periods differ")
    manifest = json.loads((args.motion_bank / "manifest.json").read_text())
    motion_ids = {command_key(item["nominal_command"]): item for item in manifest["motions"]}
    cases = {}
    if args.speeds:
        cases.update(
            {
                fixed_name((0, round(speed * 100), 0)): (0, round(speed * 100), 0)
                for speed in args.speeds
            }
        )
    if args.commands:
        cases.update(
            {fixed_name(command_key(command)): command_key(command) for command in args.commands}
        )
    if not cases:
        defaults = [(0, tick, 0) for tick in (-40, -20, -10, -5, 5, 10, 20, 40)]
        if "case_names" in native:
            defaults = [
                (-50, 0, 0),
                (5, 0, 0),
                (50, 0, 0),
                (0, -20, 0),
                (0, -5, 0),
                (0, 5, 0),
                (0, 20, 0),
                (0, 0, -40),
                (0, 0, -5),
                (0, 0, 5),
                (0, 0, 40),
                (0, 0, 0),
            ]
            defaults.extend(key for key in motion_ids if sum(x != 0 for x in key) > 1)
            defaults = [key for key in defaults if fixed_name(key) in native["case_names"]]
        if not args.cases:
            cases.update({fixed_name(key): key for key in defaults})
    cases.update({name: None for name in args.cases or []})
    if not cases:
        raise ValueError("No supported evaluation cases to render")
    playback = Playback(args.motion_bank, visual_model=args.visual_model)
    camera, options = mujoco.MjvCamera(), mujoco.MjvOption()
    camera_setup(camera, playback)
    if args.view == "side":
        camera.azimuth, camera.elevation = 90.0, -11.0
    options.geomgroup[3] = 0
    options.geomgroup[2] = 1
    model = playback.robot.model
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer,
        imageio.get_writer(
            args.output, fps=25, codec="libx264", macro_block_size=2, ffmpeg_log_level="error"
        ) as writer,
    ):
        for name, key in cases.items():
            old, old_end = policy_clip(baseline, name, key)
            new, new_end = policy_clip(native, name, key)
            expert = None
            expert_title = "MPC-WBC | steady"
            seconds = round(args.seconds / dt)
            if key is not None:
                entry = motion_ids[key]
                playback.filter(entry["motion_id"])
                clip = playback.clip
                mask = np.isclose(clip["command"], np.asarray(key) / 100, atol=1e-6, rtol=0.0).all(
                    -1
                )
                indices = np.flatnonzero(mask)
                bounds = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
                steady = max(bounds, key=len)
                quat = Rotation.from_quat(clip["base_quat"][steady], scalar_first=True)
                yaw = quat.as_euler("xyz")[:, 2]
                vx, vy = clip["base_lin_vel"][steady, :2].T
                wz = quat.inv().apply(clip["base_ang_vel"][steady])[:, 2]
                expert = dict(
                    pose=np.concatenate(
                        [
                            clip[field][steady]
                            for field in ("base_pos", "base_quat", "leg_q", "wheel_q")
                        ],
                        -1,
                    ),
                    command=clip["command"][steady],
                    contact=clip["contact_mask"][steady],
                    velocity=np.stack(
                        (
                            np.cos(yaw) * vx + np.sin(yaw) * vy,
                            -np.sin(yaw) * vx + np.cos(yaw) * vy,
                            wz,
                        ),
                        -1,
                    ),
                    lift=clip["contact_point"][steady, :, 2],
                )
                if entry["source"]["type"] == "mpc_informed_generator":
                    expert_title = "MPC-informed | steady"
                seconds = min(seconds, len(steady))
            else:
                expert_title = "No recorded expert transition"
                metadata = json.loads((args.had / "results.json").read_text())
                seconds = sum(int(span) for _, span in metadata["cases"][name])
            panels = [
                (expert, len(expert["pose"]) if expert is not None else seconds, expert_title),
                (old, old_end, "V9 | MJLab"),
                (new, new_end, args.had_title),
            ]
            poses = [align(trace["pose"]) if trace is not None else None for trace, _, _ in panels]
            for step in range(0, seconds, 2):
                image = Image.new("RGB", (3 * WIDTH, HEIGHT))
                for col, ((trace, end, title), pose) in enumerate(zip(panels, poses, strict=True)):
                    if trace is None:
                        ImageDraw.Draw(image).text((16, 15), title, fill="white", font=font)
                        continue
                    t = min(step, end - 1)
                    pic = panel(
                        renderer,
                        playback,
                        camera,
                        options,
                        pose[t, :3],
                        pose[t, 3:7],
                        pose[t, 7:],
                        pose[max(0, t - 120) : t + 1 : 4, :3],
                    )
                    caption(
                        pic,
                        title,
                        step * dt,
                        trace["command"][t],
                        trace["velocity"][t],
                        trace["contact"][t],
                        trace["lift"][t].max() * 1000.0,
                        "Terminated" if step >= end else "",
                        font,
                    )
                    image.paste(pic, (col * WIDTH, 0))
                writer.append_data(np.asarray(image))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-bank", type=Path, required=True)
    parser.add_argument("--visual-model", type=Path, required=True)
    parser.add_argument("--v9", type=Path, required=True)
    parser.add_argument("--had", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--view", choices=("side", "oblique"), default="oblique")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--speeds", type=float, nargs="+")
    parser.add_argument("--command", dest="commands", type=float, nargs=3, action="append")
    parser.add_argument(
        "--case", dest="cases", action="append", help="Show a recorded policy switch case"
    )
    parser.add_argument("--had-title", default="HAD | MJLab")
    render(parser.parse_args())


if __name__ == "__main__":
    main()
