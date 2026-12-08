"""Native MuJoCo scene playback and CPU-compatible MP4 recording."""
from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

import mujoco as mj
import numpy as np

CAMERAS = ("third_person", "side", "front", "button")


def frame_state(scene, clip, index):
    if clip["qpos"].shape[1] == scene.model.nq:
        scene.data.qpos[:] = clip["qpos"][index]
        mj.mj_forward(scene.model, scene.data)
        scene.colors(clip["button_triggered"][index])
    else:
        press = clip["button_press_reference"][index]
        scene.set_state(clip["qpos"][index], press=press)
        scene.colors((False, False))


def record(scene, clip, output, camera, fps=25, width=800, height=448, phase=None):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    times = clip["timestamps"]
    begin, end = times[0], times[-1]
    if phase:
        matching = np.flatnonzero(clip["task_phase"] == phase)
        if not matching.size:
            raise ValueError(f"Clip has no {phase} phase")
        begin = max(begin, times[matching[0]]-.28)
        end = min(end, times[matching[-1]]+.28)
    indices = np.searchsorted(times, np.arange(begin, end+1e-9, 1./fps)).clip(0, len(times)-1)
    m = scene.model
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.stem+"_", suffix=".mp4",
                                     delete=False) as temp:
        temporary = Path(temp.name)
    command = [
        "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-threads", "2", "-crf", "21", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(temporary),
    ]
    try:
        with mj.Renderer(m, height=height, width=width) as renderer, subprocess.Popen(
            command, stdin=subprocess.PIPE,
        ) as encoder:
            for index in indices:
                frame_state(scene, clip, index)
                renderer.update_scene(scene.data, camera=camera)
                encoder.stdin.write(renderer.render().tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f"Video encoding failed for {path}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def play(make_scene, files):
    import glfw

    if not glfw.init():
        raise RuntimeError("GLFW could not open a display")
    window = glfw.create_window(1280, 720, "Go2 Push Elevator", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("GLFW could not create the MuJoCo viewer window")
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    camera = mj.MjvCamera()
    option = mj.MjvOption()
    perturb = mj.MjvPerturb()
    clip_id, index, time_position = 0, 0, 0.
    paused, overlay = False, False
    speed = 1.
    mouse = None
    scene = clip = render_scene = context = None

    def load():
        nonlocal scene, clip, render_scene, context, index, time_position, camera
        if context is not None:
            context.free()
        scene, clip = make_scene(files[clip_id])
        render_scene = mj.MjvScene(scene.model, maxgeom=3000)
        context = mj.MjrContext(scene.model, mj.mjtFontScale.mjFONTSCALE_150)
        camera = mj.MjvCamera()
        camera.type = mj.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid = scene.model.camera("third_person").id
        index, time_position = 0, float(clip["timestamps"][0])

    def keyboard(_, key, _scan, action, _mods):
        nonlocal index, time_position, paused, speed, clip_id, overlay
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_SPACE and action == glfw.PRESS:
            paused = not paused
        elif key in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
            paused = True
            index = int(np.clip(index+(1 if key == glfw.KEY_RIGHT else -1), 0, len(clip["timestamps"])-1))
            time_position = clip["timestamps"][index]
        elif key in (glfw.KEY_1, glfw.KEY_2, glfw.KEY_3):
            speed = (.25, .5, 1.)[key-glfw.KEY_1]
        elif key in (glfw.KEY_B, glfw.KEY_T, glfw.KEY_P, glfw.KEY_R):
            name = {glfw.KEY_B: "double_brace", glfw.KEY_T: "load_transfer",
                    glfw.KEY_P: "pressing", glfw.KEY_R: "recovery"}[key]
            rows = np.flatnonzero(clip["task_phase"] == name)
            if rows.size:
                index = int(rows[0])
                time_position = clip["timestamps"][index]
        elif key in (glfw.KEY_F1, glfw.KEY_F2, glfw.KEY_F3, glfw.KEY_F4):
            camera.type = mj.mjtCamera.mjCAMERA_FIXED
            camera.fixedcamid = scene.model.camera(CAMERAS[key-glfw.KEY_F1]).id
        elif key == glfw.KEY_F5:
            camera.type = mj.mjtCamera.mjCAMERA_FREE
            camera.lookat[:] = (-.38, 0, .44)
            camera.azimuth, camera.elevation, camera.distance = (148., -16., 2.05)
        elif key == glfw.KEY_O and action == glfw.PRESS:
            overlay = not overlay
        elif key in (glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET) and action == glfw.PRESS:
            clip_id = (clip_id+(1 if key == glfw.KEY_RIGHT_BRACKET else -1)) % len(files)
            load()

    def cursor(_, x, y):
        nonlocal mouse
        old, mouse = mouse, (x, y)
        if old is None or camera.type != mj.mjtCamera.mjCAMERA_FREE:
            return
        h = max(1, glfw.get_window_size(window)[1])
        for button, action in ((glfw.MOUSE_BUTTON_LEFT, mj.mjtMouse.mjMOUSE_ROTATE_V),
                               (glfw.MOUSE_BUTTON_RIGHT, mj.mjtMouse.mjMOUSE_MOVE_V),
                               (glfw.MOUSE_BUTTON_MIDDLE, mj.mjtMouse.mjMOUSE_ZOOM)):
            if glfw.get_mouse_button(window, button) == glfw.PRESS:
                mj.mjv_moveCamera(scene.model, action, (x-old[0])/h, (y-old[1])/h, render_scene, camera)
                break

    def scroll(_, _x, y):
        if camera.type == mj.mjtCamera.mjCAMERA_FREE:
            mj.mjv_moveCamera(scene.model, mj.mjtMouse.mjMOUSE_ZOOM, 0., -.05*y, render_scene, camera)

    def marker(position, size, color):
        if render_scene.ngeom < render_scene.maxgeom:
            geom = render_scene.geoms[render_scene.ngeom]
            mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_SPHERE, np.full(3, size), position,
                           np.eye(3).ravel(), np.asarray(color, dtype=np.float32))
            render_scene.ngeom += 1

    try:
        load()
        glfw.set_key_callback(window, keyboard)
        glfw.set_cursor_pos_callback(window, cursor)
        glfw.set_scroll_callback(window, scroll)
        previous = time.monotonic()
        while not glfw.window_should_close(window):
            now = time.monotonic()
            times = clip["timestamps"]
            if not paused:
                time_position = times[0]+(time_position-times[0]+speed*(now-previous)) % (times[-1]-times[0])
                index = max(0, int(np.searchsorted(times, time_position, side="right"))-1)
            previous = now
            frame_state(scene, clip, index)
            mj.mjv_updateScene(scene.model, scene.data, option, perturb, camera,
                               mj.mjtCatBit.mjCAT_ALL, render_scene)
            if overlay:
                marker(scene.button_center[0], .010, (0., .8, .35, .7))
                marker(scene.data.subtree_com[scene.root], .015, (.97, .74, .2, .8))
                if "contact_mask" in clip:
                    for active, point in zip(clip["contact_mask"][index], clip["contact_point"][index], strict=True):
                        if active:
                            marker(point, .009, (.26, .64, 1., .7))
                    marker(clip["manipulation_contact_point"][index], .007, (.9, .3, .27, .75))
            rect = mj.MjrRect(0, 0, *glfw.get_framebuffer_size(window))
            mj.mjr_render(rect, render_scene, context)
            phase = str(clip["task_phase"][index]).replace("_", " ").title()
            mode = "Physics" if "button_displacement" in clip else "Reference"
            text = f"{mode}  {phase}  {times[index]:.2f} s  {speed:g}x"
            if paused:
                text += "  Paused"
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT,
                           rect, text, Path(files[clip_id]).stem, context)
            glfw.swap_buffers(window)
            glfw.poll_events()
    finally:
        if context is not None:
            context.free()
        glfw.destroy_window(window)
        glfw.terminate()
