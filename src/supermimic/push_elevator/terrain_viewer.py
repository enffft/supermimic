"""Replay matched physical controls in real MuJoCo and the learned model."""

import json
import time

import mujoco
import numpy as np
import torch

from .configuration_bank import ConfigurationBank, TaskKey
from .imagination import reward_step
from .scene import SPEC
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
    key = None if args.slope is None else TaskKey(args.slope, args.distance, 0.0, "FL")
    checkpoint = read_checkpoint(args.checkpoint)
    guided = key is not None and (args.guided or checkpoint["resolved"].get("guided_brace", False))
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
        visual=bool(args.viewer or args.video),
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
                guide_goal=approach_goal(context, task.cfg["approach"]) if guided else None,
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
            logs.append(comparison)
            if args.video or args.viewer:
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
                    "slope": args.slope,
                    "case": args.case,
                    "seconds": logs[-1]["time"],
                    "reset": args.reset,
                    "real_reward": sum(x["real_reward"] for x in logs),
                    "pred_reward": sum(x["pred_reward"] for x in logs),
                    "steps": logs,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        if args.video:
            _record(env, args.video, frames, logs)
        if args.viewer:
            _view(env, frames)
    finally:
        env.close()


def _record(env, output, frames, logs):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    output.parent.mkdir(parents=True, exist_ok=True)
    view = PlaybackView(env)
    if env.phase != "loco":
        view.camera.distance = 1.75
    with (
        mujoco.Renderer(view.model, height=384, width=512) as renderer,
        imageio.get_writer(output, fps=round(1 / env.step_dt), macro_block_size=1) as writer,
    ):
        for pair, row in zip(frames, logs, strict=True):
            tiles = []
            view.snapshot(*pair[0], 0)
            physical_lookat = view.camera.lookat.copy()
            for packet, label, slug in zip(
                pair, ("MuJoCo physics", "World Model"), ("real", "pred")
            ):
                view.snapshot(*packet, 0)
                view.camera.lookat[:] = physical_lookat
                renderer.update_scene(view.data, camera=view.camera, scene_option=view.option)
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
                tiles.append(np.asarray(tile))
            writer.append_data(np.concatenate(tiles, axis=1))


def _view(env, frames):
    from mujoco import viewer

    view = PlaybackView(env)
    selected, paused = 0, False

    def keyboard(code):
        nonlocal selected, paused
        if code == ord("T"):
            selected = 1 - selected
            print(("MuJoCo physics", "World Model")[selected], flush=True)
        elif code == 32:
            paused = not paused

    print("T switches between MuJoCo physics and World Model; Space pauses.", flush=True)
    with viewer.launch_passive(view.model, view.data, key_callback=keyboard) as display:
        with display.lock():
            display.cam.azimuth = view.camera.azimuth
            display.cam.elevation = view.camera.elevation
            display.cam.distance = view.camera.distance
            display.opt.geomgroup[3] = 0
        i = 0
        while display.is_running():
            with display.lock():
                view.snapshot(*frames[i][selected], 0)
                display.cam.lookat[:] = view.camera.lookat
            display.sync()
            if not paused:
                i = (i + 1) % len(frames)
            time.sleep(env.step_dt)
