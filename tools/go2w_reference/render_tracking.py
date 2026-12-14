"""Render saved Go2W benchmark trajectories without rerunning their dynamics."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from analyze_tracking import fields_to_slices
from reference_source import aligned_source
from tracking_cases import Condition


def render(checkpoint, case, trace, meta, out, speed, width, height):
    from copy import copy

    import mediapy
    import mujoco
    import torch
    from benchmark_tracking import BatchCommands, PairedReset, scene_config
    from go2w_supermimic.core.bridge import Go2WBridge
    from mjlab.envs import ManagerBasedRlEnv

    control = BatchCommands()
    reset = PairedReset()
    config, _ = scene_config(checkpoint, case, 1, control, reset)
    control.value = torch.zeros((1, 3))
    reset.pose = torch.zeros((1, 6))
    env = ManagerBasedRlEnv(cfg=config, device="cpu")
    try:
        bridge = Go2WBridge(env)
        model = copy(env.sim.mj_model)
        frame = mujoco.MjData(model)
        origins = env.scene.env_origins[0].cpu().numpy()
        body = int(bridge.base)
        pos = bridge.robot.indexing.joint_q_adr
        leg = pos[bridge.legs].cpu().numpy()
        wheels = pos[bridge.wheels].cpu().numpy()
        s = fields_to_slices(meta["fields"])
        dt = meta["control_dt_s"]
        q = frame.qpos
        wheel_angles = np.cumsum(trace[:, s["wheel_velocity"]], axis=0)*dt
        root_joint = int(model.body_jntadr[body])
        root = int(model.jnt_qposadr[root_joint])
        if model.jnt_type[root_joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise RuntimeError("Playback model lost the Go2W floating joint")
        if width > model.vis.global_.offwidth:
            model.vis.global_.offwidth = width
        if height > model.vis.global_.offheight:
            model.vis.global_.offheight = height
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        camera.trackbodyid = body
        camera.distance, camera.azimuth, camera.elevation = 3.0, 138., -23.
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = (1, 1, 1, 0, 0, 0)
        opt.sitegroup[:] = 0
        stride = max(1, round(speed / (25*dt)))
        fps = speed / (stride*dt)
        with mujoco.Renderer(model, height, width) as renderer:
            with mediapy.VideoWriter(out, (height, width), fps=fps) as video:
                for i in range(0, len(trace), stride):
                    q[root:root+3] = trace[i, s["base_position"]] + origins
                    q[root+3:root+7] = trace[i, s["base_quat_wxyz"]]
                    q[leg] = trace[i, s["leg_position"]]
                    q[wheels] = wheel_angles[i]
                    mujoco.mj_kinematics(model, frame)
                    mujoco.mj_comPos(model, frame)
                    renderer.update_scene(frame, camera, opt)
                    video.add_image(renderer.render())
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--traces", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--select", nargs="+", help="Render only the named entries in the representative traces")
    p.add_argument("--speed", type=float, default=2.)
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--height", type=int, default=540)
    args = p.parse_args()
    if args.speed <= 0 or min(args.width, args.height) < 32:
        p.error("Positive speed and valid video dimensions are required")
    os.environ.setdefault("MUJOCO_GL", "egl")
    import torch

    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(args.traces.with_suffix(".json").read_text())
    if args.select and not set(args.select).issubset(metadata):
        p.error("Unknown representative trace")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    with aligned_source(args.reference) as source, np.load(args.traces) as data:
        sys.path[:0] = [str(source), str(source / "scripts")]
        for case, meta in metadata.items():
            if meta["trial"]["kind"] == "flat" or args.select and case not in args.select:
                continue
            out = args.output / f"{case}.mp4"
            if out.exists():
                raise FileExistsError(out)
            render(checkpoint, Condition(**meta["condition"]), data[case], meta, out,
                   args.speed, args.width, args.height)
            print(out, flush=True)


if __name__ == "__main__":
    main()
