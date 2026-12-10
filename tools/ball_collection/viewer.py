"""MuJoCo viewer for saved whole-body kinematic references."""

import argparse
import math
import subprocess
from pathlib import Path
from queue import SimpleQueue
from threading import enumerate as active_threads
from time import perf_counter, sleep

import glfw
import mujoco as mj
import numpy as np

from .scene import Robot, read_json


class Playback:
    def __init__(self, directory, *, speed=1., loop=True, follow_heading=False, lightweight=False, render_quality="standard", home=False):
        self.directory = directory
        self.scene = read_json(directory / "scene.json")
        self.robot = Robot(self.scene, lightweight_visuals=lightweight, render_quality=render_quality)
        self.generic = "movable_objects" in self.scene
        archive = directory / "episode.npz"
        if self.generic and not archive.exists():
            archive = directory / "reference.npz"
        self.clip = {}
        if archive.exists() and not home:
            with np.load(archive, allow_pickle=False) as data:
                self.clip = dict(data)
        if "robot_id" in self.clip and str(self.clip["robot_id"].item()) != self.robot.spec.name:
            raise ValueError("Episode archive and scene specify different robots")
        self.time = self.clip.get("time", np.zeros(1))
        events = directory / "task_events.json"
        if not events.exists():
            events = directory / "events.json"
        self.events = read_json(events) if self.clip and events.exists() else []
        stops = directory / "stop_events.json"
        self.stops = read_json(stops) if stops.exists() else []
        self.grasps = np.array([event["frame"] for event in self.events if event["name"] == "grasp_end"])
        self.frame = 0
        self.cursor = 0.
        self.speed = speed
        self.paused = len(self.time) == 1
        self.loop = loop
        self.camera = mj.MjvCamera()
        self.camera.azimuth = 135
        self.camera.elevation = -34
        self.camera.distance = 2.35 if self.clip else 5.
        self.camera.lookat[:] = np.asarray(self.scene["robot_initial_pose"])[:3] + [.3, 0, -.10]
        if home:
            self.camera.distance = 1.8
            self.camera.azimuth = 90. + np.degrees(self.scene.get("initial_yaw", 0.))
            self.camera.elevation = -6.
        self.option = mj.MjvOption()
        self.option.geomgroup[3] = 0
        self.overlays = set()
        self.follow = bool(self.clip)
        self.follow_heading = follow_heading
        self.camera_heading = None
        self.follow_offset = np.array([.25, 0, .18])
        self.presentation = self.scene.get("visualization", {}).get("style") == "presentation"
        if self.presentation:
            self.option.geomgroup[4] = 1
            if not home:
                self.camera.distance = 2.65
            self.follow_offset = np.array([.43, 0, .25])

    def seek(self, frame):
        self.frame = int(np.clip(frame, 0, len(self.time) - 1))
        self.cursor = self.time[self.frame]

    def advance(self, elapsed):
        if self.paused:
            return False
        self.cursor += self.speed * elapsed
        if self.cursor >= self.time[-1]:
            if self.loop:
                self.cursor %= self.time[-1]
            else:
                self.seek(len(self.time) - 1)
                self.paused = True
                return True
        self.frame = min(int(np.searchsorted(self.time, self.cursor)), len(self.time) - 1)
        return False

    def apply(self):
        if not self.clip:
            return
        d, i = self.clip, self.frame
        if self.generic:
            from tools.interaction_generation.scene import joint_pose, moving_entities

            objects = d["object_reference_poses"][i].copy()
            for index, obj in enumerate(moving_entities(self.scene)):
                if "joint" in obj:
                    objects[index] = joint_pose(obj, d["object_joint_reference_positions"][i, index])
            balls = None
        else:
            objects = None
            balls = d["ball_reference_positions"][i]
        self.robot.set_pose(np.r_[d["base_pos"][i], d["base_quat"][i]],
                            d["leg_q"][i], d["wheel_q"][i], d["arm_q"][i],
                            d["gripper_q"][i], balls, objects=objects)
        if self.follow:
            offset = self.follow_offset
            if self.follow_heading:
                # Face the robot from the same relative angle as it turns.
                w, x, y, z = d["base_quat"][i]
                yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                heading = math.degrees(yaw)
                if self.camera_heading is not None:
                    self.camera.azimuth = (self.camera.azimuth + heading - self.camera_heading) % 360
                self.camera_heading = heading
                offset = self.follow_offset[0] * np.array([math.cos(yaw), math.sin(yaw), 0.])
                offset[2] = self.follow_offset[2]
            self.camera.lookat[:] = d["base_pos"][i] * [1, 1, 0] + offset
        else:
            self.camera_heading = None

    def status(self):
        if not self.clip:
            return "Kinematic Reference\nModel and scene", f"{self.scene.get('task_type', 'Ball collection')}\nScene only"
        d, i = self.clip, self.frame
        if self.generic:
            return self.interaction_status(d, i)
        ball = int(d["active_ball_id"][i])
        tcp = ", ".join(f"{x:.3f}" for x in d["ee_pose_actual_world"][i, :3])
        velocity = ", ".join(f"{x:.3f}" for x in d["ee_velocity_world"][i, :3])
        tracking = np.linalg.norm(d["ee_pose_actual_world"][i, :3] - d["ee_pose_reference_world"][i, :3])
        support_count = d["contact_mask"][i].sum()
        support_label = "COM to diagonal" if support_count == 2 else "Support margin"
        support_value = abs(d["support_margin"][i]) if support_count == 2 else d["support_margin"][i]
        labels, values = (f"Kinematic Reference\nTime / phase\nBall / grasped\nCollected\nBase speed\nTCP world (m)\nTCP velocity (m/s)\nJaw opening\nYaw / contacts\nTCP error / {support_label}",
                f"{self.speed:g}x {'paused' if self.paused else ''}\n"
                f"{self.time[i]:.2f} / {self.time[-1]:.2f} s   {d['task_phase'][i]}\n"
                f"{str(ball + 1) if ball >= 0 else '-'} / {np.count_nonzero(self.grasps <= i)}\n"
                f"{sum(d['ball_in_basket_reference'][i])} / {len(self.scene['balls'])}\n"
                f"{np.linalg.norm(d['base_lin_vel'][i, :2]):.3f} m/s\n{tcp}\n{velocity}\n"
                f"{d['gripper_opening'][i] * 1000:.1f} mm\n"
                f"{d['base_ang_vel'][i, 2]:+.2f} rad/s / {support_count}/4\n"
                f"{tracking*1000:.3f} / {support_value*1000:.1f} mm")
        if 8 in self.overlays and "base_command_body" in d:
            command = " / ".join(f"{x:+.3f}" for x in d["base_command_body"][i])
            labels += "\nBody vx / vy / wz"
            values += "\n" + command
            stop = next((event["reason"] for event in self.stops
                         if event["start_s"] <= self.time[i] <= event["end_s"]), "")
            if stop:
                labels += "\nMeasured stop"
                values += "\n" + stop
        if 9 in self.overlays and "moment_balance_residual" in d:
            labels += "\nPoint contact residual"
            values += f"\n{d['force_balance_residual'][i]:.2f} N / {d['moment_balance_residual'][i]:.2f} Nm"
            if d["dynamics_mass_boundary_mask"][i]:
                values += " (mass boundary)"
        return labels, values

    def interaction_status(self, d, i):
        active = int(d["active_object_index"][i])
        contact = d["contact_reference"][i, active] if active >= 0 else "no_contact"
        position_error = np.linalg.norm(d["ee_pose_actual_world"][i, :3] - d["ee_pose_reference_world"][i, :3])
        return ("Kinematic Reference Playback\nTime / phase\nObject / contact\nBase speed / wheels\n"
                "TCP position error\nJaw opening",
                f"{d['task_type'].item()}  {self.speed:g}x {'paused' if self.paused else ''}\n"
                f"{self.time[i]:.2f} / {self.time[-1]:.2f} s   {d['task_phase'][i]}\n"
                f"{d['active_object_id'][i] or '-'} / {contact}\n"
                f"{np.linalg.norm(d['base_lin_vel'][i, :2]):.3f} m/s / {d['contact_mask'][i].sum()}/4\n"
                f"{position_error * 1000:.3f} mm\n{d['gripper_opening'][i] * 1000:.1f} mm")

    def key(self, key):
        if key == glfw.KEY_SPACE and len(self.time) > 1:
            if not self.loop and self.paused and self.frame == len(self.time) - 1:
                self.seek(0)
            self.paused = not self.paused
        elif key in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
            self.paused = True
            self.seek(self.frame + (1 if key == glfw.KEY_RIGHT else -1))
        elif key == glfw.KEY_HOME:
            self.seek(0)
        elif key == glfw.KEY_L:
            self.loop = not self.loop
        elif key in (glfw.KEY_EQUAL, glfw.KEY_MINUS, glfw.KEY_KP_ADD, glfw.KEY_KP_SUBTRACT):
            factor = 2 if key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD) else .5
            self.speed = float(np.clip(self.speed * factor, .25, 2.))
        elif key in (glfw.KEY_N, glfw.KEY_P, glfw.KEY_R, glfw.KEY_U) and self.events:
            event_name = {glfw.KEY_R: "release", glfw.KEY_U: "reorient_start"}.get(key)
            events = [e["frame"] for e in self.events if event_name is None or e["name"] == event_name]
            if not events:
                return
            if key == glfw.KEY_P:
                self.seek(max((frame for frame in events if frame < self.frame), default=0))
            else:
                self.seek(next((frame for frame in events if frame > self.frame), events[0] if events else self.frame))
            self.paused = True
        elif glfw.KEY_F1 <= key <= glfw.KEY_F6:
            picks = [e["frame"] for e in self.events if e["name"] == "grasp_start"]
            index = key - glfw.KEY_F1
            if index < len(picks):
                self.seek(picks[index])
                self.paused = True
        elif glfw.KEY_0 <= key <= glfw.KEY_9:
            group = key - glfw.KEY_0
            self.overlays.symmetric_difference_update({group})
            self.option.geomgroup[3] = int(6 in self.overlays)
        elif key == glfw.KEY_F:
            self.follow = not self.follow
        elif key == glfw.KEY_M:
            self.follow = False
            self.camera.lookat[:] = self.robot.data.qpos[:3] - [0, 0, .16]
            self.camera.distance = 1.65

    def draw(self, view):
        if not self.clip:
            return
        d, i = self.clip, self.frame

        def line(a, b, color, width=.004):
            if view.ngeom >= view.maxgeom or np.linalg.norm(b - a) < 1e-6:
                return
            geom = view.geoms[view.ngeom]
            mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                            np.eye(3).ravel(), np.asarray(color, dtype=np.float32))
            mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, width, a, b)
            view.ngeom += 1

        def path(points, color):
            points = points[np.linspace(0, len(points) - 1, min(240, len(points))).astype(int)]
            for a, b in zip(points[:-1], points[1:]):
                line(a, b, color)

        if 1 in self.overlays:
            path(d["base_pos"] * [1, 1, 0] + [0, 0, .008], (.25, .65, 1., .8))
        if 2 in self.overlays:
            window = slice(max(0, i - 90), i + 91, 3)
            path(d["ee_pose_reference_world"][window, :3], (1., .55, .1, .8))
            path(d["ee_pose_actual_world"][window, :3], (.15, .9, .8, .8))
        if 3 in self.overlays:
            from scipy.spatial.transform import Rotation

            tcp = d["ee_pose_actual_world"][i]
            axes = Rotation.from_quat(tcp[[4, 5, 6, 3]]).as_matrix()
            for axis, color in zip(axes.T, np.eye(3)):
                line(tcp[:3], tcp[:3] + .11 * axis, (*color, 1), .006)
            if self.generic and (active := int(d["active_object_index"][i])) >= 0:
                from tools.interaction_generation.scene import moving_entities, rotation, transform

                obj = moving_entities(self.scene)[active]
                local = obj.get("interaction_site", self.scene["task_goals"][active].get("grasp_site"))
                if local is not None:
                    site = transform(d["object_reference_poses"][i, active], np.asarray(local))
                    for axis, color in zip(rotation(site).as_matrix().T, np.eye(3)):
                        line(site[:3], site[:3] + .08 * axis, (*color, .85))
        if 4 in self.overlays:
            phases = d.get("contact_phase")
            colors = {"ROLLING": (.2, .9, .35, 1.), "STANCE": (1., .8, .2, 1.), "SWING": (.2, .5, 1., 1.)}
            for wheel, point in enumerate(d["contact_point"][i]):
                state = phases[i, wheel] if phases is not None else "ROLLING"
                color = colors[state]
                if abs(d["lateral_slip_residual"][i, wheel]) > .02:
                    color = (1., .2, .15, 1.)
                line(point, point + [0, 0, .065], color, .007)
        if 5 in self.overlays:
            points = d["contact_point"][i, [0, 1, 3, 2]][d["contact_mask"][i, [0, 1, 3, 2]]]
            if len(points) == 2:
                line(points[0], points[1], (.3, .85, .55, .9))
            else:
                for a, b in zip(points, np.roll(points, 1, axis=0)):
                    line(a, b, (.3, .85, .55, .9))
            com = d["com_pos"][i]
            line(com, com * [1, 1, 0], (.9, .25, .7, 1), .006)
            if "base_nominal_pos" in d:
                line(d["base_nominal_pos"][i], d["base_pos"][i], (1., .5, .1, 1))
        if 7 in self.overlays:
            for wheel in range(4):
                centers = d["wheel_center_fk"][:, wheel]
                point = centers[i]
                axis = d["wheel_axis_world"][i, wheel]
                rolling = np.cross(axis, [0., 0., 1.])
                rolling /= np.linalg.norm(rolling)
                color = (.23, .65, 1., .8)
                path(centers[max(0, i - 45):i + 1:2], color)
                line(point, point + .12 * axis, (1., .8, .2, 1))
                line(point, point + .10 * rolling, (.2, .9, .3, 1))
                if d["contact_mask"][i, wheel]:
                    slip = d["lateral_slip_residual"][i, wheel]
                    line(point, point + 3 * slip * np.cross([0., 0., 1.], rolling), (1., .2, .25, 1))
                else:
                    grounded = np.flatnonzero(d["contact_mask"][i:, wheel])
                    if len(grounded):
                        path(centers[i:i + grounded[0] + 1], color)
        if 8 in self.overlays:
            point = d["base_pos"][i]
            velocity = d["base_lin_vel"][i] * [1., 1., 0.]
            line(point, point + velocity, (.2, .7, 1., 1.), .009)
        if 9 in self.overlays and "contact_force_world" in d:
            for wheel in np.flatnonzero(d["contact_mask"][i]):
                point = d["contact_point"][i, wheel]
                force = d["contact_force_world"][i, wheel]
                color = (.26, .9, .35, 1.) if d["contact_force_valid_mask"][i, wheel] else (1., .45, .15, 1.)
                line(point, point + .001 * force, color, .008)
        if 0 in self.overlays and "arm_mount_world" in d:
            mount = d["arm_mount_world"][i]
            line(mount, mount + .004 * d["arm_reaction_force_world"][i], (.95, .33, .13, 1.), .008)
            line(mount, mount + .012 * d["arm_reaction_torque_world"][i], (.84, .3, .93, 1.), .008)


def run_native(playback, args):
    """Stream saved kinematic states into MuJoCo's interactive desktop viewer."""
    from mujoco import viewer

    keys = SimpleQueue()
    robot = playback.robot
    playback.paused |= args.paused
    playback.apply()
    mj.mj_forward(robot.model, robot.data)
    previous_threads = set(active_threads())
    handle = viewer.launch_passive(robot.model, robot.data, key_callback=keys.put,
                                   show_left_ui=False, show_right_ui=False)
    # MuJoCo requests shutdown asynchronously. Let its UI thread release its
    # OpenGL context before Python exits or a different episode opens.
    ui_threads = [thread for thread in active_threads()
                  if thread not in previous_threads and thread.name.endswith("(_launch_internal)")]
    try:
        with handle.lock():
            for setting in ("azimuth", "elevation", "distance"):
                setattr(handle.cam, setting, getattr(playback.camera, setting))
            handle.cam.lookat[:] = playback.camera.lookat
            handle.opt.geomgroup[:] = playback.option.geomgroup
            if args.no_shadows or args.lightweight:
                handle.user_scn.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        handle.sync()
        start = previous = perf_counter()
        while handle.is_running():
            tick = perf_counter()
            if args.seconds is not None and tick - start >= args.seconds:
                break
            frame = playback.frame
            refreshed = False
            while not keys.empty():
                key = keys.get()
                if key == glfw.KEY_ESCAPE:
                    return 0
                if (args.motion_bank or args.playlist) and key in (glfw.KEY_PAGE_UP, glfw.KEY_PAGE_DOWN):
                    return -1 if key == glfw.KEY_PAGE_UP else 1
                playback.key(key)
                refreshed = True
            finished = playback.advance(tick - previous)
            previous = tick
            if playback.frame != frame or refreshed:
                with handle.lock():
                    azimuth = playback.camera.azimuth
                    playback.apply()
                    if playback.follow:
                        handle.cam.lookat[:] = playback.camera.lookat
                        handle.cam.azimuth += (playback.camera.azimuth - azimuth + 180) % 360 - 180
                    if refreshed:
                        handle.opt.geomgroup[:] = playback.option.geomgroup
                    mj.mj_camlight(robot.model, robot.data)
                handle.sync()
            if finished and args.playlist:
                # Give the native window a refresh to display the last pose.
                sleep(.06)
                return 1
            sleep(max(0., 1. / args.fps - (perf_counter() - tick)))
    finally:
        handle.close()
        for thread in ui_threads:
            thread.join(timeout=2.)
    return 0


def run(playback, args):
    from OpenGL import GL
    from PIL import Image

    if not glfw.init():
        raise RuntimeError("GLFW could not connect to DISPLAY")
    rendering = args.screenshots or args.video
    playback.paused = playback.paused or args.paused
    playback.overlays.update(args.overlay)
    glfw.window_hint(glfw.VISIBLE, glfw.FALSE if rendering else glfw.TRUE)
    glfw.window_hint(glfw.SAMPLES, 4 if args.render_quality == "high" else 0)
    window = glfw.create_window(args.width, args.height, f"{playback.robot.spec.name} | {playback.directory.name}", None, None)
    if window is None:
        glfw.terminate()
        raise RuntimeError("GLFW window creation failed")
    glfw.make_context_current(window)
    renderer = GL.glGetString(GL.GL_RENDERER).decode()
    samples = int(GL.glGetIntegerv(GL.GL_SAMPLES))
    if samples:
        GL.glEnable(GL.GL_MULTISAMPLE)
    print(f"OpenGL renderer: {renderer}, framebuffer {glfw.get_framebuffer_size(window)}, MSAA {samples}×",
          flush=True)
    if not any(name in renderer.lower() for name in ("llvmpipe", "softpipe", "swrast", "software")):
        glfw.destroy_window(window)
        glfw.terminate()
        raise RuntimeError("A CPU software OpenGL renderer is required")
    model, data = playback.robot.model, playback.robot.data
    view = mj.MjvScene(model, maxgeom=1400)
    context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_100)
    use_offscreen = args.render_quality == "high"
    if use_offscreen:
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, context)
        print(f"MuJoCo offscreen MSAA {context.offSamples}×", flush=True)

    def draw(hud=True):
        playback.apply()
        mj.mj_camlight(model, data)
        width, height = glfw.get_framebuffer_size(window)
        if use_offscreen and (width, height) != (context.offWidth, context.offHeight):
            mj.mjr_resizeOffscreen(width, height, context)
        rect = mj.MjrRect(0, 0, width, height)
        mj.mjv_updateScene(model, data, playback.option, None, playback.camera, mj.mjtCatBit.mjCAT_ALL, view)
        if args.lightweight or args.no_shadows:
            view.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
            view.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        playback.draw(view)
        mj.mjr_render(rect, view, context)
        if hud and not (args.clean or playback.presentation):
            labels, values = playback.status()
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT, rect, labels, values, context)
        return rect

    bank_step = 0

    def key_callback(_window, key, _scancode, action, _mods):
        nonlocal bank_step
        if action in (glfw.PRESS, glfw.REPEAT):
            if args.motion_bank and key in (glfw.KEY_PAGE_UP, glfw.KEY_PAGE_DOWN):
                bank_step = 1 if key == glfw.KEY_PAGE_DOWN else -1
                glfw.set_window_should_close(window, True)
            elif key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)
            else:
                playback.key(key)

    last_mouse = glfw.get_cursor_pos(window)

    def mouse(_window, x, y):
        nonlocal last_mouse
        dx, dy = x - last_mouse[0], y - last_mouse[1]
        last_mouse = x, y
        height = max(1, glfw.get_window_size(window)[1])
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT):
            action = mj.mjtMouse.mjMOUSE_ROTATE_V
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT):
            action = mj.mjtMouse.mjMOUSE_MOVE_V
            playback.follow = False
        else:
            return
        mj.mjv_moveCamera(model, action, dx / height, dy / height, view, playback.camera)

    glfw.set_key_callback(window, key_callback)
    glfw.set_cursor_pos_callback(window, mouse)
    glfw.set_scroll_callback(window, lambda _w, _x, y: mj.mjv_moveCamera(
        model, mj.mjtMouse.mjMOUSE_ZOOM, 0, -.045 * y, view, playback.camera))

    def pixels(rect):
        rgb = np.empty((rect.height, rect.width, 3), np.uint8)
        mj.mjr_readPixels(rgb, None, rect, context)
        return np.ascontiguousarray(rgb[::-1])

    try:
        if args.screenshots:
            args.screenshots.mkdir(parents=True, exist_ok=True)
            picks = [("start", 0)]
            for event in playback.events:
                if event["name"] in ("pregrasp", "grasp_end", "lift_end", "reorient_start", "reorient_end", "touchdown", "release", "contact", "actuation_end"):
                    label = event["object_id"] if playback.generic else event["ball_id"] + 1
                    picks.append((f"{event['name']}_{label}", event["frame"]))
            if not playback.clip:
                Image.fromarray(pixels(draw())).save(args.screenshots / "scene.png")
                playback.key(glfw.KEY_M)
                Image.fromarray(pixels(draw())).save(args.screenshots / "robot_detail.png")
                picks = []
            if len(playback.time) > 1:
                if not playback.events:
                    picks.extend((f"motion_{i}", frame) for i, frame in
                                 enumerate(np.linspace(0, len(playback.time) - 1, 5).astype(int)[1:-1], 1))
                picks.append(("finish", len(playback.time) - 1))
            for name, frame in picks:
                playback.seek(frame)
                if args.side_screenshots:
                    playback.follow = False
                    base = playback.clip["base_pos"][frame]
                    yaw = playback.clip["base_rpy"][frame, 2]
                    height = .26 if not playback.generic and name.startswith("release_") else .20
                    playback.camera.lookat[:] = base[:3] * [1, 1, 0] + [.40 * np.cos(yaw), .40 * np.sin(yaw), height]
                    playback.camera.azimuth = np.degrees(yaw) + 100.
                    playback.camera.elevation = -9.
                    playback.camera.distance = 1.40
                    if playback.presentation:
                        playback.camera.lookat[2] = .47
                        playback.camera.elevation = -14.
                        playback.camera.distance = 2.05
                Image.fromarray(pixels(draw())).save(args.screenshots / f"{name}.png")
            if playback.clip and not playback.generic and playback.clip["ball_in_basket_reference"][-1].any():
                playback.seek(len(playback.time) - 1)
                camera = playback.camera
                saved = (playback.follow, camera.lookat.copy(), camera.distance, camera.elevation)
                playback.follow = False
                camera.lookat[:] = np.asarray(playback.scene["basket_pose"][:3]) + [.16, .04, .04]
                camera.distance = 1.26
                camera.elevation = -78
                Image.fromarray(pixels(draw(hud=False))).save(args.screenshots / "basket_contents.png")
                playback.follow, lookat, camera.distance, camera.elevation = saved
                camera.lookat[:] = lookat
        if args.video:
            fps = args.video_fps
            rect = draw()
            command = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-threads", "1", "-f", "rawvideo",
                       "-pixel_format", "rgb24", "-video_size", f"{rect.width}x{rect.height}", "-framerate",
                       str(fps), "-i", "-", "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p",
                       str(args.video)]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                time = args.video_start
                end_time = min(playback.time[-1], args.video_end if args.video_end is not None else playback.time[-1])
                if time >= end_time:
                    raise ValueError("Video interval contains no motion")
                focus = [event["time_s"] for event in playback.events
                         if event["name"] in ("grasp_start", "release")]
                while time < end_time:
                    playback.seek(np.searchsorted(playback.time, time))
                    interaction = any(-1.25 < time - event < 1.15 for event in focus)
                    playback.speed = min(1., args.video_speed) if interaction else args.video_speed
                    encoder.stdin.write(pixels(draw()).tobytes())
                    time += playback.speed / fps
                playback.seek(np.searchsorted(playback.time, end_time))
                for _ in range(fps):
                    encoder.stdin.write(pixels(draw()).tobytes())
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError("ffmpeg encoding failed")
        if not rendering:
            start = previous = perf_counter()
            while not glfw.window_should_close(window):
                now = perf_counter()
                if args.seconds and now - start >= args.seconds:
                    break
                playback.advance(now - previous)
                previous = now
                rect = draw()
                if not (args.clean or playback.presentation):
                    mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMLEFT, rect,
                                   "Space pause   Arrows step   +/- speed   Home reset   L loop\nN/P events   F1-F6 picks   R releases   F follow   M close-up   0-9 overlays   Esc",
                                   "", context)
                if args.motion_bank:
                    label = f"{playback.directory.parent.name} / {playback.directory.name}  |  PGUP / PGDN   F1 pick   U upright   R release"
                    mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMLEFT, rect, label, "", context)
                if use_offscreen:
                    mj.mjr_blitBuffer(rect, rect, 1, 0, context)
                glfw.swap_buffers(window)
                was_paused = playback.paused
                glfw.poll_events()
                remaining = max(0., 1 / args.fps - (perf_counter() - now))
                if playback.paused:
                    glfw.wait_events_timeout(remaining + .55)
                    previous = perf_counter()
                else:
                    sleep(remaining)
                    if was_paused:
                        previous = perf_counter()
    finally:
        context.free()
        glfw.destroy_window(window)
        glfw.terminate()
    return bank_step


def dataset_episode(root, episode_id):
    import json

    with (root / "dataset_index.jsonl").open() as index:
        for line in index:
            row = json.loads(line)
            if row["episode_id"] == episode_id:
                return root / Path(row["scene_path"]).parent
    raise ValueError(f"No episode named {episode_id} in {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--episode", type=Path)
    source.add_argument("--dataset", type=Path, help="Select a qualified episode from dataset_index.jsonl")
    source.add_argument("--motion-bank", type=Path, help="Browse accepted episodes using Page Up / Page Down")
    source.add_argument("--playlist", type=Path, help="Play a JSONL list of episodes in order and exit after the last one")
    parser.add_argument("--task", help="Filter Motion Bank or playlist by task ID")
    parser.add_argument("--ball-count", type=int, help="Filter a Dynamic Motion Bank by sphere count")
    parser.add_argument("--sample", help="Start at a specific Motion Bank episode ID")
    parser.add_argument("--episode-id", help="Dataset episode ID, for example ep_000")
    parser.add_argument("--screenshots", type=Path)
    parser.add_argument("--side-screenshots", action="store_true", help="Capture trajectory frames from the robot's side")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--video-speed", type=float, default=2.)
    parser.add_argument("--video-fps", type=int, default=10)
    parser.add_argument("--video-start", type=float, default=0.)
    parser.add_argument("--video-end", type=float)
    parser.add_argument("--no-shadows", action="store_true")
    parser.add_argument("--overlay", action="append", type=int, default=[], choices=range(10))
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--seconds", type=float, help="Close a desktop window after this duration")
    parser.add_argument("--fps", type=float, default=50., help="Maximum reference updates per second")
    parser.add_argument("--speed", type=float, default=1., help="Initial desktop playback speed (0.25 to 2)")
    parser.add_argument("--once", action="store_true", help="Pause at the end of the episode")
    parser.add_argument("--follow-heading", action="store_true", help="Rotate the follow camera with the robot")
    parser.add_argument("--lightweight", action="store_true", help="Simplify display meshes and disable shadows for CPU playback")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--paused", action="store_true", help="Start desktop playback paused")
    parser.add_argument("--home", action="store_true", help="Inspect the current robot home pose in the episode scene")
    parser.add_argument("--render-quality", choices=("standard", "high"), default="standard")
    args = parser.parse_args()
    rendering = bool(args.screenshots or args.video)
    if rendering and args.lightweight and args.render_quality == "high":
        parser.error("--lightweight and --render-quality high select different render paths")
    args.width = args.width or (1280 if args.render_quality == "high" else 800)
    args.height = args.height or (720 if args.render_quality == "high" else 520)
    if args.task and not (args.motion_bank or args.playlist):
        parser.error("--task requires --motion-bank or --playlist")
    if args.ball_count is not None and not args.motion_bank:
        parser.error("--ball-count requires --motion-bank")
    if args.sample and not args.motion_bank:
        parser.error("--sample requires --motion-bank")
    if args.playlist and (rendering or args.home):
        parser.error("--playlist is for native episode playback")
    if args.dataset:
        if not args.episode_id:
            parser.error("--dataset requires --episode-id")
        try:
            args.episode = dataset_episode(args.dataset, args.episode_id)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    if args.side_screenshots and not args.screenshots:
        parser.error("--side-screenshots requires --screenshots")
    if not all(math.isfinite(value) and value > 0 for value in (args.video_speed, args.fps)):
        parser.error("--video-speed and --fps must be positive")
    if not .25 <= args.speed <= 2.:
        parser.error("--speed must be between 0.25 and 2")
    if args.video_fps <= 0 or args.video_start < 0:
        parser.error("--video-fps must be positive and --video-start nonnegative")
    if args.video and args.video.exists():
        parser.error("--video target already exists")
    entries = [args.episode]
    index = 0
    if args.motion_bank or args.playlist:
        import json

        index_file = args.playlist or args.motion_bank / "index.jsonl"
        index_root = index_file.parent
        try:
            dynamic_index = index_root / "index.json"
            if args.motion_bank and not index_file.exists() and dynamic_index.is_file():
                rows = []
                for key in json.loads(dynamic_index.read_text()):
                    scene = read_json(index_root / key / "scene.json")
                    if args.ball_count is None or len(scene["balls"]) == args.ball_count:
                        rows.append(dict(episode_id=key, directory=key, task="ball_collection"))
            else:
                if args.ball_count is not None:
                    parser.error("--ball-count requires a Dynamic Motion Bank index.json")
                rows = [json.loads(line) for line in index_file.read_text().splitlines() if line]
            rows = [row for row in rows if not args.task or row["task"] == args.task]
            if not rows:
                parser.error("No accepted episodes match the selected task")
            if args.sample:
                index = next((i for i, row in enumerate(rows) if row["episode_id"] == args.sample), -1)
                if index < 0:
                    parser.error(f"No accepted episode {args.sample!r} matches the selected task")
            entries = [index_root / row["directory"] for row in rows]
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
    while True:
        episode = entries[index]
        if not (episode / "scene.json").is_file():
            parser.error(f"No scene.json found in {episode.resolve()}")
        if args.playlist:
            print(f"{index + 1}/{len(entries)}  {rows[index]['task']}  {rows[index]['episode_id']}", flush=True)
        playback = Playback(episode, speed=args.speed, loop=not (args.once or args.playlist),
                            follow_heading=args.follow_heading,
                            lightweight=args.lightweight, render_quality=args.render_quality if rendering else "standard",
                            home=args.home)
        if args.playlist and len(playback.time) < 2:
            parser.error(f"No playable reference in {episode.resolve()}")
        step = (run if rendering else run_native)(playback, args)
        if not step:
            break
        if args.playlist:
            index = max(0, index + step)
            if index >= len(entries):
                break
        else:
            index = (index + step) % len(entries)


if __name__ == "__main__":
    main()
