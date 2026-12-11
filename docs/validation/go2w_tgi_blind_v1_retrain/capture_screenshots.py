"""Replay selected TGI fixed cases and assemble pre-reset MuJoCo screenshots."""

import argparse
import json
from pathlib import Path

import mujoco
import torch
from OpenGL import GL
from PIL import Image, ImageDraw, ImageFont
from tools.evaluate_go2w_tgi_blind_v1 import PROFILE, rollout

from unisupermimic.rl.algos.supermimic.geometry import matvec
from unisupermimic.rl.algos.supermimic.networks import Policy
from unisupermimic.tasks.velocity.go2w.config import load_config
from unisupermimic.tasks.velocity.go2w.contract import TGI_CHECKPOINT_SCHEMA
from unisupermimic.tasks.velocity.go2w.env import make_go2w_env

HEIGHTS_CM = (2, 4, 8, 12, 16, 20)
SEED = 2027
WIDTH, HEIGHT, GAP = 386, 204, 14
PADDING = 22
BACKGROUND = "#f5f7f8"
INK = "#152733"
SECONDARY = "#485e69"
GREEN = "#15635b"
RED = "#a03038"
FONTS = Path("/usr/share/fonts/truetype/dejavu")
PANELS = {
    "flat_tracking": (
        "Flat ground",
        (
            ("latest", "stop", 0),
            ("latest", "forward", 0),
            ("latest", "backward", 0),
            ("latest", "left", 0),
            ("latest", "yaw_left", 0),
            ("latest", "coupled_left", 0),
        ),
    ),
    "rough_and_slopes": (
        "Rough ground and slopes",
        (("latest", "rough", 2), ("latest", "slope_up", 2), ("latest", "slope_down", 2)),
    ),
    "stairs_and_steps": (
        "Single steps and consecutive stairs",
        (
            ("best", "single_step_up", 1),
            ("best", "multi_stairs_up", 1),
            ("latest", "single_step_down", 3),
            ("latest", "multi_stairs_down", 3),
        ),
    ),
    "difficult_cases": (
        "Climbing comparison and high obstacles",
        (
            ("best", "multi_stairs_up", 1),
            ("latest", "multi_stairs_up", 1),
            ("latest", "multi_stairs_up", 5),
            ("latest", "single_step_down", 5),
        ),
    ),
}


def font(size, bold=False):
    path = FONTS / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    return ImageFont.truetype(str(path), size) if path.is_file() else ImageFont.load_default(size)


def case_key(case):
    return case["name"], case["level"], case["seed"]


def render_frames(env, cases, frames):
    model = env.get_playback_model(0)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, WIDTH)
    model.vis.global_.offheight = max(model.vis.global_.offheight, HEIGHT)
    # Color the authored collision bodies and stairs on the renderer's model only.
    for geom in range(model.ngeom):
        label = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
        if label.startswith("tgi_step_"):
            index = int(label.rsplit("_", 1)[1])
            model.geom_rgba[geom] = (0.32 + 0.07 * index, 0.48 + 0.04 * index, 0.52, 1.0)
        elif label.endswith("_wheel_collision"):
            # The visual wheel mesh already occupies the same pose.
            model.geom_group[geom] = 5
        elif label.startswith("robot/") and model.geom_group[geom] == 3:
            model.geom_rgba[geom] = (
                (0.86, 0.90, 0.92, 1) if "/base_" in label else (0.69, 0.74, 0.78, 1)
            )
    option = mujoco.MjvOption()
    option.geomgroup[:] = 1
    option.geomgroup[5] = 0
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    rendered = []
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH, max_geom=2000) as renderer:
        renderer_name = GL.glGetString(GL.GL_RENDERER).decode()
        for case, sequence in zip(cases, frames, strict=True):
            images = []
            stair = case["domain"] >= 4
            high_obstacle = stair and case["level"] >= 4
            camera.azimuth = 123 if high_obstacle else 155
            camera.elevation = -40 if high_obstacle else -25
            first = sequence[0]["root"]
            last = sequence[-1]["root"]
            for frame in sequence:
                data.qpos[:] = frame["qpos"]
                data.qvel[:] = 0
                mujoco.mj_forward(model, data)
                camera.lookat[:] = frame["root"]
                camera.distance = 1.7
                if stair:
                    camera.lookat[0] = 0.75 * frame["root"][0] + 0.125 * (first[0] + last[0])
                    camera.distance = 2.05
                camera.lookat[2] -= 0.15
                renderer.update_scene(data, camera=camera, scene_option=option)
                images.append(Image.fromarray(renderer.render().copy()))
            rendered.append(images)
    return renderer_name, rendered


def replay(checkpoint, evaluation, selection):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    contract = saved["task_contract"]
    if contract["schema"] != TGI_CHECKPOINT_SCHEMA or saved["iteration"] != evaluation["iteration"]:
        raise ValueError("Checkpoint and fixed report must describe the same TGI Actor")
    task = load_config(PROFILE, saved.get("env_overrides", ()))
    task.collector_tensor_device = "cpu"
    reference = {case_key(case): case for case in evaluation["cases"]}
    cases = [reference[key] for key in selection]
    width = 16
    env = make_go2w_env(task, num_envs=width, backend_type="mujoco")
    try:
        if env.supermimic_contract != contract:
            raise ValueError("Screenshot scene differs from the checkpoint's task contract")
        cfg = saved["args"]
        mdp = env.supermimic_mdp
        actor = Policy(
            mdp.obs_dim,
            mdp.goal_frame_dim,
            hist=cfg["hist"],
            num_joints=16,
            hidden=cfg["policy_hidden"],
            goal_mode="direct",
            direct_spec=mdp.policy_spec,
        )
        actor.load_state_dict(saved["pi"], strict=True)
        actor.eval()
        command = env.command_manager.get_term("velocity")
        evaluate_terminations = env._compute_termination_and_reset_flags
        captured = [{} for _ in cases]
        horizons = {case["budget_steps"] for case in cases}
        step = 0

        def capture_before_reset():
            nonlocal step
            evaluate_terminations()
            step += 1
            terminal = env.reset_buf[: len(cases)]
            if step % 10 and step not in horizons and not terminal.any():
                return
            qpos = env.backend.get_state_views(("qpos",), device="cpu")["qpos"]
            position, rotation, lin, ang, _, _ = command.state()
            body = rotation.transpose(-1, -2)
            actual = torch.cat((matvec(body, lin)[:, :2], matvec(body, ang)[:, 2:3]), -1)
            for i, sequence in enumerate(captured):
                sequence[step] = dict(
                    seconds=round(step * env.cfg.ctrl_dt, 3),
                    qpos=qpos[i].numpy().copy(),
                    root=position[i].tolist(),
                    actual=actual[i].tolist(),
                    peak_nonwheel_n=float(env.velocity_terrain_tags["nonwheel_peak_n"][i]),
                )

        env._compute_termination_and_reset_flags = capture_before_reset
        measured = rollout(actor, env, cases + [cases[-1]] * (width - len(cases)))[: len(cases)]
        frames = []
        for expected, actual, sequence in zip(cases, measured, captured, strict=True):
            end = actual["steps"]
            middle = min((i for i in sequence if i <= end), key=lambda i: abs(i - end / 2))
            frames.append([sequence[min(20, end)], sequence[middle], sequence[end]])
            actual["fixed_evaluation"] = {
                key: expected[key] for key in ("steps", "passed", "fall", "illegal_collision")
            }
        renderer, views = render_frames(env, cases, frames)
        return renderer, {
            case_key(case): (case, sequence, images)
            for case, sequence, images in zip(measured, frames, views, strict=True)
        }
    finally:
        env.close()
        env.backend.close()


def montage(path, title, entries):
    title_height, label_height, footer_height = 66, 37, 42
    row_height = label_height + HEIGHT + footer_height + GAP
    size = (2 * PADDING + 3 * WIDTH + 2 * GAP, title_height + len(entries) * row_height + PADDING)
    page = Image.new("RGB", size, BACKGROUND)
    draw = ImageDraw.Draw(page)
    draw.text((PADDING, 13), title, fill=INK, font=font(24, True))
    draw.text(
        (PADDING, 44),
        "Frozen Actor | CPU MuJoCo | snapshots from the physical replay | seed 2027",
        fill=SECONDARY,
        font=font(13),
    )
    for i, (role, case, frames, images) in enumerate(entries):
        y = title_height + i * row_height
        key = case["name"].replace("_", " ").title()
        if case["domain"] >= 4:
            key += f", {HEIGHTS_CM[case['level']]} cm"
        elif case["domain"] > 0:
            key += f", level {case['level']}"
        label = (
            f"{key}   |   {role} #{case['iteration']}   |   "
            f"cmd vx/vy/wz {' / '.join(f'{x:+.2f}' for x in case['goal'])}"
        )
        draw.text((PADDING, y + 7), label, fill=INK, font=font(16, True))
        outcome = "PASS" if case["passed"] else "FAIL"
        stroke = GREEN if case["passed"] else RED
        draw.text((size[0] - PADDING - 48, y + 7), outcome, fill=stroke, font=font(14, True))
        for j, (frame, image) in enumerate(zip(frames, images, strict=True)):
            x = PADDING + j * (WIDTH + GAP)
            top = y + label_height
            page.paste(image, (x, top))
            draw.rectangle((x, top, x + WIDTH - 1, top + HEIGHT - 1), outline="#c6d3d9")
            footer = top + HEIGHT
            dx = frame["root"][0] - frames[0]["root"][0]
            suffix = (
                f" | contact {frame['peak_nonwheel_n']:.0f} N" if frame["peak_nonwheel_n"] else ""
            )
            draw.text(
                (x + 2, footer + 3),
                f"{frame['seconds']:.2f} s | dx {dx:+.2f} m{suffix}",
                fill=INK,
                font=font(12, True),
            )
            speed = " / ".join(f"{v:+.2f}" for v in frame["actual"])
            draw.text(
                (x + 2, footer + 20), f"Measured vx/vy/wz {speed}", fill=SECONDARY, font=font(12)
            )
    page.save(path, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--best", type=Path, required=True)
    parser.add_argument("--latest", type=Path, required=True)
    parser.add_argument("--best-eval", type=Path, required=True)
    parser.add_argument("--latest-eval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panels", nargs="+", choices=PANELS, default=list(PANELS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    audits, renderers = {}, {}
    for role in ("best", "latest"):
        selected = dict.fromkeys(
            (name, level, SEED)
            for panel in args.panels
            for key, name, level in PANELS[panel][1]
            if key == role
        )
        if not selected:
            continue
        evaluation = json.loads(getattr(args, f"{role}_eval").read_text())
        renderer, audit = replay(getattr(args, role), evaluation, selected)
        renderers[role] = renderer
        audits[role] = {
            key: (case | {"iteration": evaluation["iteration"]}, frames, images)
            for key, (case, frames, images) in audit.items()
        }
    manifest = {}
    for panel in args.panels:
        title, selection = PANELS[panel]
        items = [(role, *audits[role][(name, level, SEED)]) for role, name, level in selection]
        montage(args.output / f"{panel}.png", title, items)
        manifest[panel] = [
            {
                "role": role,
                "case": case,
                "frames": [{k: v for k, v in frame.items() if k != "qpos"} for frame in frames],
            }
            for role, case, frames, _ in items
        ]
    (args.output / "screenshots.json").write_text(
        json.dumps({"renderers": renderers, "panels": manifest}, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
