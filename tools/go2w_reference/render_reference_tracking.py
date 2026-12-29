"""Render recorded evaluation poses with their fixed and enveloped command comparison."""
import argparse
from pathlib import Path
import json

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from tools.go2w_motion.viewer import LEGS, Playback, camera_setup, path_trace

WIDTH, HEIGHT = 384, 272
AXES = ("vx", "vy", "wz")


def align_quaternion(quat, heading):
    q = Rotation.from_quat(quat[:, [1, 2, 3, 0]])
    initial = q[0].as_euler("xyz")[2] - heading
    result = (Rotation.from_euler("z", -initial) * q).as_quat()
    return result[:, [3, 0, 1, 2]]


def panel(renderer, playback, camera, options, pos, quat, joints, history):
    playback.robot.set_pose(pos, quat, joints[:12], joints[12:])
    camera.lookat[:] = pos - [0., 0., .16]
    renderer.update_scene(playback.robot.data, camera, scene_option=options)
    trail = history.copy()
    trail[:, 2] = .008
    path_trace(renderer.scene, trail, (.24, .65, .93, .95), width=2.)
    return Image.fromarray(renderer.render().copy())


def caption(image, title, time, command, velocity, contact, lift, notice, font):
    canvas = ImageDraw.Draw(image)
    canvas.rounded_rectangle((8, 8, WIDTH-8, 72), radius=6, fill="#182028")
    canvas.text((16, 13), f"{title}    {time:4.2f} s", fill="#f9fbff", font=font)
    def format_velocity(values):
        return "   ".join(f"{axis} {value:+.3f}" for axis, value in zip(AXES, values))
    canvas.text((16, 31), f"Command  {format_velocity(command)}", fill="#c6dcf5", font=font)
    canvas.text((16, 49), f"Measured  {format_velocity(velocity)}", fill="#f9fbff", font=font)
    canvas.rounded_rectangle((8, HEIGHT-42, WIDTH-8, HEIGHT-8), radius=6, fill="#182028")
    for i, (leg, grounded) in enumerate(zip(LEGS, contact)):
        x = 16+36*i
        canvas.ellipse((x, HEIGHT-30, x+7, HEIGHT-23), fill="#73dd96" if grounded else "#ffa74f")
        canvas.text((x+9, HEIGHT-33), leg, fill="#f9fbff", font=font)
    canvas.text((163, HEIGHT-33), f"Lift {max(0., lift):.1f} mm    {notice}", fill="#f9fbff", font=font)


def render(args):
    with np.load(args.evaluation / "telemetry.npz") as payload:
        data = {name: payload[name] for name in payload.files}
    result = json.loads((args.evaluation / "results.json").read_text())
    baseline = None
    if args.baseline_evaluation:
        with np.load(args.baseline_evaluation / "telemetry.npz") as payload:
            baseline = {name: payload[name] for name in ("values", "physical", "commands", "envelope", "first_done", "dt")}
        if baseline["dt"] != data["dt"]:
            raise ValueError("Both evaluations must use the same control period")
    manifest = json.loads((args.motion_bank / "manifest.json").read_text())
    index = {tuple(row["nominal_command"]): row["motion_id"] for row in manifest["motions"]}
    playback = Playback(args.motion_bank, visual_model=args.visual_model)
    camera = mujoco.MjvCamera()
    camera_setup(camera, playback)
    if args.view == "side":
        camera.azimuth, camera.elevation = 90., -11.
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    options.geomgroup[2] = 1
    model = playback.robot.model
    model.vis.global_.offwidth = WIDTH
    model.vis.global_.offheight = HEIGHT
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
    dt = float(data["dt"])
    args.output.mkdir(parents=True, exist_ok=True)
    targets_by_axis = {"vx": (0., .30, -.30), "vy": (-.05, .05, -.10, .10, -.20, .20),
                       "wz": (-.10, .10, -.20, .20, -.40, .40)}
    for name in args.axes:
        axis, targets = AXES.index(name), targets_by_axis[name]
        if args.targets:
            targets = args.targets
        filename = f"huber_comparison_{name}.mp4" if baseline is None else f"had_{name}_{args.view}.mp4"
        output = args.output / filename
        with (
            mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer,
            imageio.get_writer(output, fps=25, codec="libx264", macro_block_size=2) as writer,
        ):
            for target in targets:
                command = np.zeros(3)
                command[axis] = target
                playback.filter(index[tuple(command)])
                ref = playback.clip
                source_type = playback.row.get("source", {}).get("type")
                reference_title = "MPC-WBC reference" if source_type == "mpc_wbc_physical" else "Kinematic reference"
                ref_joints = np.concatenate((ref["leg_q"], ref["wheel_q"]), axis=-1)
                variants = []
                choices = ((data, False, f"MJLab {result['iteration']:,}, fixed"),
                           (data, True, f"MJLab {result['iteration']:,}, envelope"))
                if baseline is not None:
                    choices = ((baseline, False, "Before HAD"), (data, False, "After HAD"))
                for record, mode, title in choices:
                    selection = np.isclose(record["commands"], command).all(-1) & (record["envelope"] == mode)
                    col = int(np.flatnonzero(selection)[0])
                    trace, physical = record["values"][:, col], record["physical"][:, col]
                    variants.append((trace, physical, align_quaternion(physical[:, 3:7], trace[0, 5]),
                                     int(record["first_done"][col])-1, title))
                # 25 fps at twice recorded real time (stride four at 50 Hz).
                for t in range(0, min(round(6/dt), len(ref["time"])-1), 4):
                    image = Image.new("RGB", (WIDTH*3, HEIGHT))
                    ref_index = t+1  # The physical telemetry is recorded after each step.
                    ref_pos = ref["base_pos"]
                    pic = panel(renderer, playback, camera, options, ref_pos[ref_index], ref["base_quat"][ref_index],
                                ref_joints[ref_index], ref_pos[max(0, ref_index-120):ref_index+1:4])
                    caption(pic, reference_title, ref_index*dt, ref["command"][ref_index],
                            playback.reference[ref_index], ref["contact_mask"][ref_index],
                            ref["contact_point"][ref_index, :, 2].max()*1000, "", font)
                    image.paste(pic, (0, 0))
                    for column, (trace, physical, quat, last, title) in enumerate(variants, 1):
                        k = min(t, max(0, last))
                        poses = physical[:, :3]
                        pic = panel(renderer, playback, camera, options, poses[k], quat[k], physical[k, 7:23],
                                    poses[max(0, k-120):k+1:4])
                        caption(pic, title, ref_index*dt, trace[k, 14:17], trace[k, :3], trace[k, 6:10] > .5,
                                trace[k, 10:14].max()*1000, "Terminated" if t > last else "", font)
                        image.paste(pic, (column*WIDTH, 0))
                    writer.append_data(np.asarray(image))
        print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-bank", type=Path, default=Path("data/go2w_motion_bank"))
    parser.add_argument("--visual-model", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-evaluation", type=Path, help="Render reference, baseline and post-training")
    parser.add_argument("--view", choices=("oblique", "side"), default="oblique")
    parser.add_argument("--targets", type=float, nargs="+")
    parser.add_argument("--axes", nargs="+", choices=AXES, default=("vy", "wz"),
                        help="Include vx to render standing, forward and backward motion")
    render(parser.parse_args())
