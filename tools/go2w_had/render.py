"""Three-column playback of the expert, stock V9 and stock-tested HAD policy."""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageFont
from scipy.spatial.transform import Rotation

from tools.go2w_motion.viewer import Playback, camera_setup
from tools.go2w_reference.render_reference_tracking import HEIGHT, WIDTH, caption, panel


def load(path):
    with np.load(path / "telemetry.npz", allow_pickle=False) as data:
        return dict(data)


def policy_clip(record, speed):
    lane = np.flatnonzero(np.isclose(record["speeds"], speed))[0]
    return {
        k: v[:, lane] for k, v in record.items() if k not in ("ends", "failures", "speeds", "dt")
    }, int(record["ends"][lane])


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
    motion_ids = {
        round(item["nominal_command"][1] * 100): item["motion_id"]
        for item in manifest["motions"]
        if item["nominal_command"][0] == 0 and item["nominal_command"][2] == 0
    }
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
        for speed in args.speeds:
            playback.filter(motion_ids[round(speed * 100)])
            clip = playback.clip
            expert = dict(
                pose=np.concatenate(
                    [clip[key] for key in ("base_pos", "base_quat", "leg_q", "wheel_q")], -1
                ),
                command=clip["command"],
                velocity=playback.reference,
                contact=clip["contact_mask"],
                lift=clip["contact_point"][..., 2],
            )
            start = int(np.flatnonzero(np.isclose(expert["command"][:, 1], speed))[0])
            expert = {key: data[start:] for key, data in expert.items()}
            old, old_end = policy_clip(baseline, speed)
            new, new_end = policy_clip(native, speed)
            panels = [
                (expert, len(expert["pose"]), "MPC-WBC expert"),
                (old, old_end, "V9 | MJLab"),
                (new, new_end, args.had_title),
            ]
            poses = [align(trace["pose"]) for trace, _, _ in panels]
            for step in range(0, min(round(args.seconds / dt), len(expert["pose"])), 2):
                image = Image.new("RGB", (3 * WIDTH, HEIGHT))
                for col, ((trace, end, title), pose) in enumerate(zip(panels, poses, strict=True)):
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
    parser.add_argument(
        "--speeds", type=float, nargs="+", default=[-0.4, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.4]
    )
    parser.add_argument("--had-title", default="HAD 120 min | MJLab")
    render(parser.parse_args())


if __name__ == "__main__":
    main()
