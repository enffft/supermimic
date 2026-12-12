"""Render PPO control and support regions with detached MuJoCo scene geometry."""

import json
import time
from contextlib import ExitStack
from itertools import pairwise

import mujoco
import numpy as np
import torch

from .configuration_bank import TaskKey
from .ppo_climbing import ClimbingVector, build_env, load_policy
from .rewards import root_angle_sq
from .unilab.evaluate import PlaybackView
from .unilab.feet import GO2_FOOT_RADIUS, go2_feet_world


class ClimbingView(PlaybackView):
    def __init__(self, env):
        super().__init__(env)
        task = env.task
        key = int(task.key_index[0])
        steep = task.bank.keys[key].slope >= 60
        self.camera.azimuth = 58 if steep else 120
        self.camera.elevation = -18 if steep else -24
        self.camera.distance = 1.8
        self.origin = task.region.origin[key].numpy()
        self.basis = task.region.frame[key].numpy()
        self.lower = task.region.lower[key].numpy()
        self.upper = task.region.upper[key].numpy()

    @staticmethod
    def geometry(scene, kind, size, position, rotation, color):
        if scene.ngeom == scene.maxgeom:
            return None
        geom = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        mujoco.mjv_initGeom(geom, kind, size, position, rotation, color)
        geom.category = mujoco.mjtCatBit.mjCAT_DECOR
        geom.transparent = int(color[-1] < 1)
        return geom

    def draw_regions(self, scene, row=0):
        self.draw_goal_markers(scene, row, button=False)
        normal = self.basis[:, 2]
        rotation = self.basis.ravel()
        for lower, upper in zip(self.lower, self.upper, strict=True):
            center = self.origin + self.basis[:, :2] @ ((lower + upper) / 2)
            self.geometry(
                scene,
                mujoco.mjtGeom.mjGEOM_BOX,
                np.r_[(upper - lower) / 2, 0.0015],
                center + 0.002 * normal,
                rotation,
                (0.10, 0.87, 0.27, 0.46),
            )
        task = self.env.task
        button = task.bank.caps[task.key_index[row], 0].numpy().copy()
        button += (0.003 - float(self.data.qpos[19])) * normal
        radius = task.config["scene"]["button_diameter"] / 2
        phi = np.linspace(0, 2 * np.pi, 25)
        ring = button + radius * (np.c_[np.cos(phi), np.sin(phi)] @ self.basis[:, :2].T)
        kind = mujoco.mjtGeom.mjGEOM_CAPSULE
        for start, end in pairwise(ring):
            geom = self.geometry(
                scene,
                kind,
                np.full(3, 0.0018),
                start,
                rotation,
                (1.0, 0.80, 0.08, 1.0),
            )
            if geom is not None:
                mujoco.mjv_connector(geom, kind, 0.0018, start, end)
        for foot, color in zip(
            ("FL", "FR"), ((1, 0.37, 0.24, 1), (0.96, 0.38, 0.55, 1)), strict=True
        ):
            pos = self.data.geom(f"robot/{foot}_foot_collision").xpos.copy()
            self.geometry(
                scene,
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.full(3, GO2_FOOT_RADIUS + 0.003),
                pos,
                rotation,
                color,
            )


def report(env, step, actor=None, row=0):
    task = env.task
    state = task.pose_state()
    key = task.key_index
    goal = task.bank.qpos[key, :7]
    feet, _ = go2_feet_world(state)
    sole = feet[:, :2] - GO2_FOOT_RADIUS * task.bank.normals[key, None]
    slope = task.bank.keys[int(key[row])].slope
    slopes = task.config["curriculum"]["slopes"]
    return {
        "time_s": round(step * task.dt, 3),
        "slope_deg": slope,
        "curriculum_level": slopes.index(slope) + 1,
        "velocity_command": task.guidance(state).velocity[row].tolist(),
        "front_region_distance_m": task.region.rows(key).distance(sole)[row].tolist(),
        "front_normal_force_n": task.preferred_support_force[row].tolist(),
        "rear_ground": (task.contact_force[row, 0, 2:, 2] > 0.1).tolist(),
        "brace_hold_s": float(task.hold[row]) * task.dt,
        "root_position_error_m": float((state[:, :3] - goal[:, :3]).norm(dim=-1)[row]),
        "root_orientation_error_deg": float(root_angle_sq(state, goal).sqrt().rad2deg()[row]),
        "brace_success": bool(
            task.braced[row] and not task.wrong[row] and not task.collision_latched[row]
        ),
        "manipulation_ready": bool(task.ready[row]),
    }


@torch.inference_mode()
def play_policy(
    args,
    cfg,
    payload,
    *,
    view_cls=ClimbingView,
    report_step=report,
    build=build_env,
    load=load_policy,
    vector_cls=ClimbingVector,
):
    row = getattr(args, "world", 0)
    until_done = getattr(args, "until_done", False)
    env = build(
        cfg,
        num_envs=getattr(args, "envs", 1),
        backend="mujoco",
        key=TaskKey(args.slope, args.distance, args.lateral, "FL"),
        reset=2 if args.reset == "braced" else 0 if args.reset in ("standing", "medium") else 1,
        visual=bool(not args.headless or args.screenshot or args.video),
    )
    try:
        view = view_cls(env)
        view.print_reference()
        actor = load(env, cfg, payload)
        vector = vector_cls(env)
        paused = False
        show_ghost = show_markers = True

        def keyboard(code):
            nonlocal paused, show_ghost, show_markers
            if code == ord("G"):
                show_ghost = not show_ghost
            elif code == ord("M"):
                show_markers = not show_markers
            elif code == 32:
                paused = not paused

        def overlays(scene):
            if show_ghost:
                view.draw_brace_goal(scene, row)
            if show_markers:
                view.draw_regions(scene, row)

        trace = []
        outcomes = None
        with ExitStack() as stack:
            display = renderer = video = None
            if not args.headless:
                from mujoco import viewer

                display = stack.enter_context(
                    viewer.launch_passive(view.model, view.data, key_callback=keyboard)
                )
                with display.lock():
                    display.cam.azimuth = view.camera.azimuth
                    display.cam.elevation = view.camera.elevation
                    display.cam.distance = view.camera.distance
                    display.opt.geomgroup[3] = 0
                    display.user_scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
                print(
                    "G toggles the reference Go2, M toggles regions and markers, Space pauses.",
                    flush=True,
                )
            if args.screenshot or args.video:
                renderer = stack.enter_context(mujoco.Renderer(view.model, width=640, height=400))
            if args.video:
                import imageio.v2 as imageio

                args.video.parent.mkdir(parents=True, exist_ok=True)
                video = stack.enter_context(
                    imageio.get_writer(args.video, fps=25, macro_block_size=1)
                )
            step = 0
            obs = vector.get_observations()
            while step < args.steps and (display is None or display.is_running()):
                started = time.monotonic()
                if display is not None:
                    with display.lock():
                        view.snapshot(*(x.numpy() for x in env.task.qstate()), row)
                        display.cam.lookat[:] = view.camera.lookat
                        display.user_scn.ngeom = 0
                        overlays(display.user_scn)
                    display.sync()
                if not paused:
                    if renderer and (
                        video is not None and step % 2 == 0 or args.screenshot and step == 0
                    ):
                        view.snapshot(*(x.numpy() for x in env.task.qstate()), row)
                        renderer.update_scene(
                            view.data, camera=view.camera, scene_option=view.option
                        )
                        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
                        overlays(renderer.scene)
                        rgb = renderer.render()
                        if video is not None:
                            video.append_data(rgb)
                        if args.screenshot and step == 0:
                            from PIL import Image

                            args.screenshot.parent.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(rgb).save(args.screenshot)
                    item = report_step(env, step, actor, row)
                    trace.append(item)
                    if step % 50 == 0 or (
                        step and item.get("active_head") != trace[-2].get("active_head")
                    ):
                        print(json.dumps(item), flush=True)
                    obs, _, done, _ = vector.step(actor(obs))
                    step += 1
                    if until_done and done[row]:
                        values = env.task.last_stats["climb_outcomes"][row].tolist()
                        outcomes = dict(zip(env.task.OUTCOMES, values, strict=True))
                        break
                if display is not None:
                    time.sleep(max(0, env.step_dt - (time.monotonic() - started)))
        result = {"reference": view.reference_info(row), "trace": trace}
        if until_done:
            result.update(world=row, terminal_outcomes=outcomes)
        return result
    finally:
        env.close()
