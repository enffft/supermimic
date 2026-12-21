"""Play a Go2W Blind checkpoint with the reference robot's visual meshes."""

import argparse
import math
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from evaluate import HEIGHTS, FixedCommand, configure
from reference_source import aligned_source

TOOL_DIR = Path(__file__).resolve().parent
V8_TERRAIN_HEIGHTS = {
    "up": (0.02, 0.04, 0.08, 0.12, 0.16, 0.20, 0.22, 0.25),
    "down": (0.02, 0.04, 0.08, 0.12, 0.16, 0.20, 0.22, 0.25),
    "platform": (0.02, 0.04, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.35, 0.40),
}


def show(args, source):
    sys.path[:0] = [str(source), str(source / "scripts")]
    import mujoco
    import torch
    from go2w_supermimic.core.bridge import Go2WBridge
    from go2w_supermimic.core.policy import load_actor
    from mjlab.envs import ManagerBasedRlEnv

    torch.set_num_threads(1)
    if args.external_onnx:
        from external_actor import ExternalActor

        checkpoint = external_protocol(args)
        actor = None
        external_actor = ExternalActor(args.external_onnx)
    else:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint.get("actor_input_schema") == "v9_motion_270":
            from go2w_supermimic.core.policy import StatefulActor
            actor = StatefulActor(checkpoint, args.device)
        else:
            actor = load_actor(checkpoint, args.device)
        external_actor = None
    controls = FixedCommand()
    controls.value = (args.vx, args.vy, args.wz)
    wheel_noise = checkpoint.get("motion_estimator_config", {}).get("wheel_velocity_noise_amplitude", 0.) if args.training_wheel_noise else 0.
    cfg = configure(checkpoint, args.terrain_kind, args.terrain_level, controls, wheel_noise)
    cfg.auto_reset = True
    cfg.commands["twist"].debug_vis = False
    cfg.viewer.entity_name = "robot"
    cfg.viewer.origin_type = cfg.viewer.OriginType.ASSET_ROOT
    cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = 2.4, -22.0, 138.0
    cfg.viewer.width, cfg.viewer.height = 960, 720
    cfg.viewer.geom_group = (1, 1, 1, int(args.collisions), 0, 0)
    cfg.viewer.site_group = (0, 0, 0, 0, 0, 0)

    env = ManagerBasedRlEnv(cfg=cfg, device=args.device,
                            render_mode="rgb_array" if args.snapshot else None)
    try:
        bridge = Go2WBridge(env)
        external = external_actor.bind(bridge, slice(None)) if external_actor else None

        resettable = external if external is not None else actor if hasattr(actor, "reset") else None

        def action_for(observation):
            if external is not None:
                return external(observation["actor"][:, -3:])
            return bridge.env_action(actor(observation["actor"]))

        if checkpoint.get("env_action_order", bridge.to_env) != bridge.to_env or abs(checkpoint["dt"] - env.step_dt) > 1e-8:
            raise ValueError("Checkpoint action order or control timestep differs from this scene")
        model = env.sim.mj_model
        visual_meshes = [model.mesh(int(model.geom_dataid[i])).name.rsplit("/", 1)[-1]
                         for i in range(model.ngeom)
                         if model.geom_group[i] == 2 and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
                         and not model.geom_contype[i] and not model.geom_conaffinity[i]]
        if visual_meshes.count("wheel") != 4 or visual_meshes.count("calf") + visual_meshes.count("calf_mirror") != 4:
            raise RuntimeError("The reference Go2W wheel and calf visual meshes did not load")
        label = "External-Go2W" if external else f"Go2W Blind | {checkpoint['step']:,} iterations"
        revision = checkpoint.get("config", {}).get("terrain_revision", 1)
        del checkpoint
        terrain = f"{args.terrain_kind} L{args.terrain_level}"
        heights = V8_TERRAIN_HEIGHTS.get(args.terrain_kind) if revision >= 8 else None
        if heights is None and args.terrain_kind in ("up", "down"):
            heights = HEIGHTS
        if heights is not None:
            terrain += f" ({heights[args.terrain_level] * 100:.0f} cm)"
        title = f"{label} | {terrain}"
        print(f"{title} | {len(visual_meshes)} robot visual meshes | command {controls.value}", flush=True)
        obs, _ = env.reset(seed=args.seed)
        with torch.inference_mode():
            if args.snapshot:
                from PIL import Image

                for _ in range(args.steps):
                    obs, _, done, timeout, _ = env.step(action_for(obs))
                    if resettable is not None:
                        resettable.reset(done | timeout)
                with args.snapshot.open("xb") as output:
                    Image.fromarray(env.render()).save(output, format="PNG")
                print(f"Saved {args.snapshot}", flush=True)
            else:
                live_view(env, bridge, action_for, obs, controls.value, title, args, resettable)
    finally:
        env.close()


@contextmanager
def passive_viewer(model, data, key_callback):
    from mujoco import viewer

    existing_threads = set(threading.enumerate())
    handle = viewer.launch_passive(model, data, key_callback=key_callback,
                                   show_left_ui=False, show_right_ui=False)
    # MuJoCo 3.11 closes its passive viewer asynchronously. Join its render thread
    # before Python's GLFW exit handler can tear down the display.
    render_threads = [thread for thread in threading.enumerate()
                      if thread not in existing_threads and thread.name.endswith(" (_launch_internal)")]
    try:
        yield handle
    finally:
        handle.close()
        for thread in render_threads:
            thread.join()


def live_view(env, bridge, action_for, obs, command, title, args, external=None):
    from copy import copy

    import mujoco

    model = copy(env.sim.mj_model)
    data = mujoco.MjData(model)
    cfg = env.cfg.viewer
    reset = threading.Event()
    toggle_collisions = threading.Event()

    def key_callback(key):
        if key == ord("R"):
            reset.set()
        elif key == ord("C"):
            toggle_collisions.set()

    def render(viewer):
        sim_data = env.sim.data
        with viewer.lock():
            data.qpos[:] = sim_data.qpos[0].cpu().numpy()
            data.qvel[:] = sim_data.qvel[0].cpu().numpy()
            mujoco.mj_forward(model, data)
            if toggle_collisions.is_set():
                toggle_collisions.clear()
                viewer.opt.geomgroup[3] = not viewer.opt.geomgroup[3]
        robot = bridge.robot.data
        vx, vy = robot.root_link_lin_vel_b[0, :2].tolist()
        wz = robot.root_link_ang_vel_b[0, 2].item()
        viewer.set_texts((None, None, title,
                          f"vx / vy / wz\nCommand {command[0]:+.2f}  {command[1]:+.2f}  {command[2]:+.2f}\n"
                          f"Actual     {vx:+.2f}  {vy:+.2f}  {wz:+.2f}\nR reset  |  C collision overlay"))
        viewer.sync()

    with passive_viewer(model, data, key_callback) as viewer:
        with viewer.lock():
            viewer.opt.geomgroup[:] = cfg.geom_group
            viewer.opt.sitegroup[:] = cfg.site_group
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = int(bridge.base)
            viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = cfg.distance, cfg.elevation, cfg.azimuth
        render(viewer)
        step = 0
        while viewer.is_running() and (not args.steps or step < args.steps):
            t0 = time.perf_counter()
            if reset.is_set():
                reset.clear()
                obs, _ = env.reset(seed=args.seed)
                if external is not None:
                    external.reset()
            obs, _, done, timeout, _ = env.step(action_for(obs))
            if external is not None:
                external.reset(done | timeout)
            render(viewer)
            step += 1
            time.sleep(max(0.0, env.step_dt - (time.perf_counter() - t0)))
    print(f"Played {step} control steps.", flush=True)


def external_protocol(args):
    return {"format": "go2w-terrain-policy-v1", "history": 5, "actor_wheel_vel": False, "dt": .02,
            "config": {"seed": 0, "terrain_revision": 8,
                       "precision_optimization_config": str(args.optimization_config.resolve())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Local reference repo containing the pinned commit")
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--checkpoint", type=Path)
    policy.add_argument("--external-onnx", type=Path)
    parser.add_argument("--optimization-config", type=Path, default=TOOL_DIR / "precision_optimization_config.json",
                        help="V8 terrain and evaluation configuration")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--terrain-kind", choices=("flat", "up", "down", "platform", "slope", "rubble"), default="up")
    parser.add_argument("--terrain-level", type=int, choices=range(10), default=5,
                        help="Terrain course level (V8 stairs 0..7, platforms 0..9)")
    parser.add_argument("--vx", type=float, default=0.5)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument("--wz", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--training-wheel-noise", action="store_true")
    parser.add_argument("--collisions", action="store_true", help="Also draw the robot collision geoms")
    parser.add_argument("--steps", type=int, default=0, help="Exit after N control steps (0 means until closed)")
    parser.add_argument("--snapshot", type=Path, help="Save a headless PNG after --steps without opening a window")
    args = parser.parse_args()
    path = args.checkpoint or args.external_onnx
    if not path.is_file():
        parser.error(f"Policy not found: {path}")
    if not all(math.isfinite(v) for v in (args.vx, args.vy, args.wz)):
        parser.error("Velocity commands must be finite")
    if args.steps < 0 or args.snapshot and (not args.steps or args.snapshot.exists()):
        parser.error("A snapshot requires positive --steps and a new file")
    os.environ.setdefault("MUJOCO_GL", "egl" if args.snapshot else "glfw")
    import torch

    checkpoint = external_protocol(args) if args.external_onnx else torch.load(
        args.checkpoint, map_location="cpu", weights_only=True)
    revision = checkpoint.get("config", {}).get("terrain_revision", 1)
    if revision >= 8:
        max_level = {"up": 7, "down": 7, "platform": 9}.get(args.terrain_kind, 5)
    else:
        max_level = 5
    if args.terrain_level > max_level:
        parser.error(f"{args.terrain_kind} terrain level for revision {revision} must be 0..{max_level}")
    motion_config = TOOL_DIR / "motion_estimation_config.json" if checkpoint.get("actor_input_schema") == "v9_motion_270" else None
    del checkpoint
    if revision >= 8:
        from training_acceleration import ordered_physics

        with ordered_physics("queued", args.device):
            with aligned_source(args.reference, accelerated=True,
                                optimization_config=args.optimization_config, motion_estimation_config=motion_config) as source:
                show(args, source)
    else:
        with aligned_source(args.reference) as source:
            show(args, source)


if __name__ == "__main__":
    main()
