"""Replay matched physical controls in real MuJoCo and the learned model."""

import json
import time
from contextlib import nullcontext

import mujoco
import numpy as np
import torch

from .configuration_bank import ConfigurationBank, TaskKey
from .imagination import reward_step, surface_normal_load, transition_guidance
from .rewards import root_angle_sq
from .scene import SPEC, load_config
from .teacher import approach_goal
from .terrain_training import read_checkpoint, restore_actor
from .unilab.collector import Collector, progress_tensor
from .unilab.env import DEFAULT_BANK, make_env
from .unilab.evaluate import VELOCITIES, PlaybackView
from .world_model import ImpulseWorldModel


def _pose(state, button, model):
    nb = model.nq - 19
    p = torch.cat((state[:, :19], button[:, :nb, 0]), -1)
    v = torch.cat((state[:, 19:], button[:, :nb, 1]), -1)
    return p.cpu().numpy(), v.cpu().numpy()


@torch.no_grad()
def compare_prediction(args):
    checkpoint = read_checkpoint(args.checkpoint)
    brace_checkpoint = checkpoint["resolved"].get("guided_brace", False)
    slope = args.slope
    if slope is None and (args.guided or (args.command == "play" and brace_checkpoint)):
        slope = load_config()["curriculum"]["slopes"][0]
    key = TaskKey(slope, args.distance, args.lateral, "FL") if slope is not None else None
    guided = key is not None and (args.guided or brace_checkpoint)
    if guided and args.reset == "button-contact":
        raise ValueError("Approach-brace evaluation uses standing, wall-front, or brace resets")
    env = make_env(
        backend_type="mujoco",
        num_envs=1,
        phase="approach_brace" if guided else "button" if key else "loco",
        fixed_key=key,
        fixed_command=None if key else VELOCITIES[args.case],
        force_mani=key is not None,
        reset_kind={"standing": 0, "wall_front": 1, "brace": 2, "button-contact": 0}[args.reset],
        full_start=True,
        visual=bool(args.viewer or args.video or args.screenshot),
        bank_path=args.bank or DEFAULT_BANK,
        impulse_sensors=True,
    )
    try:
        cfg = checkpoint["resolved"]["training"]
        actor, _, alpha = restore_actor(args.checkpoint, env.device, SPEC.joint_names)
        wm = ImpulseWorldModel(env.device, env.step_dt, cfg["wm_widths"], cfg["response_rank"])
        wm.load_state_dict(checkpoint["wm"])
        collect = Collector(env, actor.eval(), cfg["execution"])
        task = env.task
        task.mani_action_alpha = alpha
        env.reset()
        view = PlaybackView(env)
        view.print_reference()
        diagnostic_action = None
        if args.reset == "button-contact":
            # Reuse the archived 90° local physics diagnostic. The Teacher
            # collector and its training resets never select these states.
            candidate = ConfigurationBank.load(
                DEFAULT_BANK.with_name("configuration_bank.json.gz")
            ).query(key)
            if candidate is None:
                raise ValueError("No archived button contact diagnostic for this goal")
            p, v = (value.clone() for value in task.qstate())
            p[0, :19] = torch.as_tensor(candidate.qpos[2], dtype=p.dtype)
            p[:, 19:] = 0.0
            v.zero_()
            env.backend.set_state_tensor(task.rows, p.contiguous(), v.contiguous())
            target = p[:, 7:19]
            task.previous_target.copy_(target)
            lo, hi = task.limits.unbind(-1)
            span = torch.where(target >= task.default, hi - task.default, task.default - lo)
            diagnostic_action = ((target - task.default) / span).clamp(-1, 1)
            task.mani_action_alpha = 1.0
        pred_state = task.pose_state()
        button = collect.button_state()
        progress = progress_tensor(task)
        loading = torch.zeros(1, 4)
        frames, logs = [], []
        front_load = task.preferred_support_force
        if guided:
            context = collect.context(task.key_index + 1, collect.physical)
            goal = approach_goal(context, task.cfg["approach"])
        else:
            goal = None
        for i in range(args.steps):
            trans = collect.step(noise=False, override_action=diagnostic_action)
            context = collect.context(trans["context"], trans["physical"])
            pred = wm(
                pred_state,
                trans["target"],
                trans["previous_target"],
                button,
                trans["physical"],
                context,
            )
            guide = (
                transition_guidance(pred_state, goal, progress[:, 2], context, task.cfg, front_load)
                if guided
                else None
            )
            reward_terms, progress, loading, _ = reward_step(
                pred_state,
                pred,
                context,
                progress,
                trans["command"],
                trans["clean"],
                trans["previous_clean"],
                trans["target"],
                loading,
                task.velocity_params,
                task.config,
                task.cfg,
                task.standing_z,
                guide_goal=goal,
                guide=guide,
            )
            pred_state, button = pred.state, pred.button
            comparison = {
                "time": (i + 1) * env.step_dt,
                "real_state": trans["next_state"][0].tolist(),
                "pred_state": pred_state[0].tolist(),
                "real_button_mm": (trans["next_button"][0, :, 0] * 1000).tolist(),
                "pred_button_mm": (button[0, :, 0] * 1000).tolist(),
                "real_peak_mm": (trans["peak"][0] * 1000).tolist(),
                "pred_peak_mm": (pred.peak[0] * 1000).tolist(),
                "real_contact_n": trans["force"][0, :, :4].tolist(),
                "pred_contact_n": pred.force[0, :, :4].tolist(),
                "real_reward": trans["reward"].item(),
                "pred_reward": sum(v.item() for v in reward_terms.values()),
                "terminated": bool(trans["terminated"][0]),
                "qualified_press": bool(trans["press"][0]),
            }
            if guided:
                front_load = surface_normal_load(pred, context)[:, :2]
                real_load = trans["next_front_load"]
                real_guide = transition_guidance(
                    trans["next_state"],
                    goal,
                    trans["next_progress"][:, 2],
                    context,
                    task.cfg,
                    real_load,
                )
                pred_guide = transition_guidance(
                    pred_state,
                    goal,
                    progress[:, 2],
                    context,
                    task.cfg,
                    front_load,
                )
                for slug, state, step_guide, load, hold in (
                    (
                        "real",
                        trans["next_state"],
                        real_guide,
                        real_load,
                        trans["next_progress"][0, 0],
                    ),
                    ("pred", pred_state, pred_guide, front_load, progress[0, 0]),
                ):
                    comparison[slug + "_guidance"] = {
                        "approach_distance_m": step_guide.distance.item(),
                        "virtual_velocity": step_guide.velocity[0].tolist(),
                        "base_position_error_m": (state[:, :3] - context.base_goal[:, :3])
                        .norm()
                        .item(),
                        "base_orientation_error_deg": torch.rad2deg(
                            root_angle_sq(state, context.base_goal).sqrt()
                        ).item(),
                        "front_normal_force_n": load[0].tolist(),
                        "action_range_alpha": task.mani_action_alpha * step_guide.gate.item(),
                        "brace_hold_seconds": hold.item(),
                    }
            logs.append(comparison)
            if args.video or args.viewer or (args.screenshot and not frames):
                frames.append(
                    (
                        _pose(trans["next_state"], trans["next_button"], env.render_model),
                        _pose(pred_state, button, env.render_model),
                    )
                )
            if comparison["terminated"] or trans["truncated"][0]:
                break
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "method": "one physical rollout; one model rollout receiving the same executed targets",
                    "checkpoint": str(args.checkpoint),
                    "slope": slope,
                    "case": args.case,
                    "seconds": logs[-1]["time"],
                    "reset": args.reset,
                    "real_reward": sum(x["real_reward"] for x in logs),
                    "pred_reward": sum(x["pred_reward"] for x in logs),
                    "reference": view.reference_info(),
                    "steps": logs,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        if args.video or args.screenshot:
            _record(env, args.video, args.screenshot, frames, logs)
        if args.viewer:
            _view(env, frames, logs)
    finally:
        env.close()


def _record(env, video, screenshot, frames, logs):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    for output in (video, screenshot):
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
    view = PlaybackView(env)
    if env.phase != "loco":
        view.camera.distance = 2.1
    with (
        mujoco.Renderer(view.model, height=384, width=512) as renderer,
        (
            imageio.get_writer(video, fps=round(1 / env.step_dt), macro_block_size=1)
            if video
            else nullcontext()
        ) as writer,
    ):
        for index, (pair, row) in enumerate(zip(frames, logs[: len(frames)], strict=True)):
            tiles = []
            view.snapshot(*pair[0], 0)
            physical_lookat = view.camera.lookat.copy()
            for packet, label, slug in zip(
                pair, ("MuJoCo physics", "World Model"), ("real", "pred")
            ):
                view.snapshot(*packet, 0)
                view.camera.lookat[:] = physical_lookat
                renderer.update_scene(view.data, camera=view.camera, scene_option=view.option)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
                view.draw_brace_goal(renderer.scene)
                view.draw_goal_markers(renderer.scene)
                tile = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(tile)
                cap = row[slug + "_button_mm"][0]
                force = np.linalg.norm(row[slug + "_contact_n"], axis=-1).sum()
                draw.rectangle((0, 0, 512, 32), fill=(25, 28, 31))
                draw.text(
                    (10, 9),
                    f"{label}   {row['time']:.2f}s   slider {cap:.2f} mm   foot load {force:.0f} N",
                    fill=(245, 245, 245),
                )
                if view.brace_pose is not None:
                    slope = view.reference_info()["Slope"]
                    draw.text(
                        (10, 32),
                        f"{slope} deg  |  Cyan: target support configuration",
                        fill=(150, 230, 255),
                    )
                tiles.append(np.asarray(tile))
            image = np.concatenate(tiles, axis=1)
            if writer is not None:
                writer.append_data(image)
            if index == 0 and screenshot:
                Image.fromarray(image).save(screenshot)
            if writer is None:
                break


def _view(env, frames, logs):
    from mujoco import viewer

    view = PlaybackView(env)
    selected, paused, show_brace_goal, show_markers = 0, False, True, True

    def keyboard(code):
        nonlocal selected, paused, show_brace_goal, show_markers
        if code == ord("T"):
            selected = 1 - selected
            print(("MuJoCo physics", "World Model")[selected], flush=True)
        elif code == 32:
            paused = not paused
        elif code == ord("G"):
            show_brace_goal = not show_brace_goal
        elif code == ord("M"):
            show_markers = not show_markers

    print("T switches between MuJoCo physics and World Model. Space pauses.", flush=True)
    if view.brace_pose is not None:
        print("G toggles the cyan Ghost. M toggles goal markers.", flush=True)
    with viewer.launch_passive(view.model, view.data, key_callback=keyboard) as display:
        with display.lock():
            display.cam.azimuth = view.camera.azimuth
            display.cam.elevation = view.camera.elevation
            display.cam.distance = view.camera.distance
            display.opt.geomgroup[3] = 0
            display.user_scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        i = 0
        last_status = -float("inf")
        while display.is_running():
            with display.lock():
                view.snapshot(*frames[i][selected], 0)
                display.cam.lookat[:] = view.camera.lookat
                display.user_scn.ngeom = 0
                if show_brace_goal:
                    view.draw_brace_goal(display.user_scn)
                if show_markers:
                    view.draw_goal_markers(display.user_scn)
            display.sync()
            now = time.monotonic()
            slug = ("real", "pred")[selected]
            stats = logs[i].get(slug + "_guidance")
            if stats and now - last_status >= 1.0:
                cmd = np.round(stats["virtual_velocity"], 3).tolist()
                forces = np.round(stats["front_normal_force_n"], 2).tolist()
                print(
                    f"{slug} {logs[i]['time']:.2f}s | Approach {stats['approach_distance_m']:.3f} m"
                    f" | Virtual velocity {cmd}"
                    f" | Root error {stats['base_position_error_m']:.3f} m"
                    f" / {stats['base_orientation_error_deg']:.1f} deg"
                    f" | Front force FL/FR {forces} N"
                    f" | Action alpha {stats['action_range_alpha']:.3f}"
                    f" | Brace hold {stats['brace_hold_seconds']:.2f} s",
                    flush=True,
                )
                last_status = now
            if not paused:
                i = (i + 1) % len(frames)
            time.sleep(env.step_dt)
