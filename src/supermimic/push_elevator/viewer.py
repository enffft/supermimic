"""Native MuJoCo support configuration browser and comparative renders."""

from __future__ import annotations

from pathlib import Path

import mujoco as mj
import numpy as np

from .configuration_bank import TaskKey, scene_for
from .workspace import STATES, solve

CAMERAS = ((47.0, -19.0), (82.0, -8.0), (0.0, -12.0), (47.0, -19.0))


def frame_pose(scene, candidate, state):
    depth = scene.button_geometry.trigger if state == 2 else 0.0
    scene.set_state(candidate.qpos[state], press=depth)


def camera_for(scene, candidate, view=0):
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation = CAMERAS[view]
    target = scene.button_mount_center
    base = candidate.qpos[0, :3] if candidate else target - np.array([0.5, 0.0, 0.4])
    camera.lookat[:] = (base + target) / 2.0
    camera.lookat[2] *= 0.83
    camera.distance = max(1.87, 1.50 + 0.45 * target[2])
    return camera


def diagnostics(render_scene, scene, candidate, state, *, loads=True):
    def marker(position, radius, color):
        item = render_scene.geoms[render_scene.ngeom]
        mj.mjv_initGeom(
            item,
            mj.mjtGeom.mjGEOM_SPHERE,
            np.full(3, radius),
            position,
            np.eye(3).ravel(),
            np.asarray(color, dtype=np.float32),
        )
        render_scene.ngeom += 1

    def arrow(position, offset, width, color):
        if np.linalg.norm(offset) < 1.0e-6:
            return
        item = render_scene.geoms[render_scene.ngeom]
        mj.mjv_initGeom(
            item,
            mj.mjtGeom.mjGEOM_ARROW,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.asarray(color, dtype=np.float32),
        )
        mj.mjv_connector(item, mj.mjtGeom.mjGEOM_ARROW, width, position, position + offset)
        render_scene.ngeom += 1

    marker(scene.button_center[0], 0.009, (0.0, 0.88, 0.40, 0.9))
    marker(candidate.com_positions[state], 0.013, (1.0, 0.73, 0.2, 0.9))
    marker(candidate.qpos[0 if candidate.brace_only else 1, :3], 0.011, (0.75, 0.37, 1.0, 0.85))
    for i, kind in enumerate(candidate.contact_types[state]):
        if not kind:
            continue
        point = candidate.contact_points[state, i]
        marker(point, 0.008, (0.25, 0.62, 1.0, 0.9))
        arrow(point, 0.053 * candidate.contact_normals[state, i], 0.003, (0.45, 0.68, 0.98, 0.85))
        if loads:
            arrow(
                point,
                0.003 * candidate.estimated_contact_forces[state, i],
                0.005,
                (1.0, 0.31, 0.2, 0.85),
            )


def description(key, scene):
    return f"{key.slope} deg  |  {key.distance:.2f} m along surface  |  {scene.button_mount_center[2]:.3f} m high"


def configuration_viewer(config, source, bank, initial, *, max_frames=None):
    import glfw

    c = config["curriculum"]
    slopes = sorted({*c["slopes"], initial.slope})
    distances = sorted(
        {
            *c["button_surface_distances"],
            initial.distance,
            *(x for values in c["auxiliary_distances"].values() for x in values),
        }
    )
    laterals = sorted({*c["lateral_offsets"], initial.lateral})
    if not glfw.init():
        raise RuntimeError("GLFW could not open a display")
    window = glfw.create_window(1280, 760, "Go2 Support Configuration", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("GLFW could not create a MuJoCo window")
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    option, perturb = mj.MjvOption(), mj.MjvPerturb()
    brace_only = bank.brace_only if bank is not None else True
    state, view, candidate_id, overlay = 0, 0, 0, False
    mouse = None
    key, scene, result, context, render_scene, camera = initial, None, None, None, None, None
    recent = {}
    dirty = True

    def load():
        nonlocal context, scene, result, render_scene, camera
        if context is not None:
            context.free()
        scene = scene_for(config, source, key, visual=True)
        result = bank.results.get(key) if bank is not None else None
        if result is None:
            if key not in recent:
                recent[key] = solve(scene_for(config, source, key), key.leg, brace_only=brace_only)
            result = recent[key]
        render_scene = mj.MjvScene(scene.model, maxgeom=2048)
        context = mj.MjrContext(scene.model, mj.mjtFontScale.mjFONTSCALE_150)
        camera = camera_for(scene, result.candidates[0] if result.valid else None, view)

    def keyboard(_, code, _scan, action, _mods):
        nonlocal state, view, candidate_id, overlay, key, dirty, camera
        if action != glfw.PRESS:
            return
        slope, distance, lateral, leg = key.slope, key.distance, key.lateral, key.leg
        if code == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif code in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
            slope = slopes[
                (slopes.index(slope) + (1 if code == glfw.KEY_RIGHT else -1)) % len(slopes)
            ]
        elif code in (glfw.KEY_UP, glfw.KEY_DOWN):
            distance = distances[
                (distances.index(distance) + (1 if code == glfw.KEY_UP else -1)) % len(distances)
            ]
        elif code in (glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET):
            lateral = laterals[
                (laterals.index(lateral) + (1 if code == glfw.KEY_RIGHT_BRACKET else -1))
                % len(laterals)
            ]
        elif code == glfw.KEY_L:
            leg = "FR" if leg == "FL" else "FL"
        elif code == glfw.KEY_C and result.valid:
            candidate_id = (candidate_id + 1) % len(result.candidates)
        elif not brace_only and code in (glfw.KEY_1, glfw.KEY_2, glfw.KEY_3):
            state = code - glfw.KEY_1
        elif code in (glfw.KEY_F1, glfw.KEY_F2, glfw.KEY_F3, glfw.KEY_F4):
            view = code - glfw.KEY_F1
            camera = camera_for(
                scene, result.candidates[candidate_id] if result.valid else None, view
            )
        elif code == glfw.KEY_O:
            overlay = not overlay
        auxiliary = distance not in c["button_surface_distances"] and distance in c[
            "auxiliary_distances"
        ].get(slope, ())
        updated = TaskKey(slope, distance, lateral, leg, auxiliary)
        if updated != key:
            key, candidate_id, dirty = updated, 0, True

    def cursor(_, x, y):
        nonlocal mouse
        old, mouse = mouse, (x, y)
        if old is None or view != 3 or camera is None:
            return
        height = max(1, glfw.get_window_size(window)[1])
        for button, action in (
            (glfw.MOUSE_BUTTON_LEFT, mj.mjtMouse.mjMOUSE_ROTATE_V),
            (glfw.MOUSE_BUTTON_RIGHT, mj.mjtMouse.mjMOUSE_MOVE_V),
            (glfw.MOUSE_BUTTON_MIDDLE, mj.mjtMouse.mjMOUSE_ZOOM),
        ):
            if glfw.get_mouse_button(window, button) == glfw.PRESS:
                mj.mjv_moveCamera(
                    scene.model,
                    action,
                    (x - old[0]) / height,
                    (y - old[1]) / height,
                    render_scene,
                    camera,
                )
                break

    def scroll(_, _x, y):
        if view == 3 and camera is not None:
            mj.mjv_moveCamera(
                scene.model, mj.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.05 * y, render_scene, camera
            )

    glfw.set_key_callback(window, keyboard)
    glfw.set_cursor_pos_callback(window, cursor)
    glfw.set_scroll_callback(window, scroll)
    frames = 0
    try:
        while not glfw.window_should_close(window) and (max_frames is None or frames < max_frames):
            if dirty:
                load()
                dirty = False
            if result.valid:
                candidate = result.candidates[candidate_id]
                frame_pose(scene, candidate, state)
                status = (
                    f"{STATES[state].upper()}  |  {key.leg}  |  Candidate {candidate_id + 1}/{len(result.candidates)}"
                    f"\nScore {candidate.quality_score:.3f}  |  Peak torque {candidate.torque_ratio:.0%}"
                    f"  |  Min support {candidate.support_normal_force:.1f} N"
                    f"\nStatic feasible  |  {result.solve_time_ms:.1f} ms  |  "
                    f"hold {'pass' if candidate.physics_hold_valid else 'unverified'}"
                )
                if overlay:
                    joint_ratio = (
                        np.abs(candidate.estimated_joint_torques[state]) / scene.torque_limits
                    )
                    status += "\nJoint peak by leg " + "  ".join(
                        f"{x:.0%}" for x in joint_ratio.reshape(4, 3).max(axis=1)
                    )
            else:
                candidate = None
                fallback = scene.model.qpos0[:19].copy()
                fallback[2] = -5.0
                scene.set_state(fallback)
                reason = result.failure_reason.replace(" (", "\n(")
                status = f"{key.leg}  |  {result.solve_time_ms:.1f} ms\n{reason}"
            mj.mjv_updateScene(
                scene.model,
                scene.data,
                option,
                perturb,
                camera,
                mj.mjtCatBit.mjCAT_ALL,
                render_scene,
            )
            if overlay and candidate is not None:
                diagnostics(render_scene, scene, candidate, state)
            rect = mj.MjrRect(0, 0, *glfw.get_framebuffer_size(window))
            mj.mjr_render(rect, render_scene, context)
            mj.mjr_overlay(
                mj.mjtFont.mjFONT_NORMAL,
                mj.mjtGridPos.mjGRID_TOPLEFT,
                rect,
                description(key, scene),
                status,
                context,
            )
            mj.mjr_overlay(
                mj.mjtFont.mjFONT_NORMAL,
                mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                rect,
                "Left/Right slope  Up/Down distance  [/] lateral  L leg  C candidate",
                (
                    "Double front brace  O overlay  F1/F2/F3/F4 camera"
                    if brace_only
                    else "1 brace  2 prepress  3 press  O overlay  F1/F2/F3/F4 camera"
                ),
                context,
            )
            frames += 1
            glfw.swap_buffers(window)
            glfw.poll_events()
    finally:
        if context is not None:
            context.free()
        glfw.destroy_window(window)
        glfw.terminate()


def render_comparisons(config, source, bank, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    distances = config["curriculum"]["button_surface_distances"]
    nominal = config["curriculum"]["nominal_surface_distance"]
    groups = {
        "slopes": [(TaskKey(slope, nominal, 0.0, "FL"), 1) for slope in (30, 40, 60, 90)],
        "wall_distances": [(TaskKey(90, dist, 0.0, "FL"), 1) for dist in distances],
        "mirrored_legs": [(TaskKey(90, nominal, 0.0, leg), 2) for leg in ("FL", "FR")],
        "nominal_states": [(TaskKey(90, nominal, 0.0, "FL"), i) for i in range(3)],
    }
    if bank.brace_only:
        groups = {
            "brace_slopes": [
                (TaskKey(slope, nominal, 0.0, "FL"), 0) for slope in config["curriculum"]["slopes"]
            ],
            "brace_wall_distances": [(TaskKey(90, dist, 0.0, "FL"), 0) for dist in distances],
        }
    for group, entries in groups.items():
        fig, axes = plt.subplots(
            1, len(entries), figsize=(3.65 * len(entries), 3.25), squeeze=False
        )
        for ax, (key, state) in zip(axes[0], entries, strict=True):
            scene = scene_for(config, source, key, visual=True)
            result = bank.results[key]
            candidate = bank.query(key)
            ax.axis("off")
            if candidate is None:
                ax.text(
                    0.5,
                    0.54,
                    result.failure_reason.replace(" (", "\n("),
                    ha="center",
                    va="center",
                    fontsize=8,
                    wrap=True,
                    transform=ax.transAxes,
                )
            else:
                frame_pose(scene, candidate, state)
                camera = camera_for(scene, candidate, 1 if group.endswith("wall_distances") else 0)
                with mj.Renderer(scene.model, height=450, width=680) as renderer:
                    renderer.update_scene(scene.data, camera=camera)
                    ax.imshow(renderer.render())
                ax.text(
                    0.5,
                    -0.065,
                    f"{STATES[state]} · peak torque {candidate.torque_ratio:.0%}"
                    f" · support ≥ {candidate.support_normal_force:.1f} N",
                    ha="center",
                    fontsize=7.5,
                    transform=ax.transAxes,
                )
            ax.set_title(
                f"{key.slope}° · {key.distance:.2f} m along plane · {key.leg}\n"
                f"{scene.button_mount_center[2]:.3f} m above floor",
                fontsize=8.5,
                loc="left",
            )
        fig.subplots_adjust(left=0.013, right=0.987, top=0.87, bottom=0.14, wspace=0.06)
        fig.savefig(output / f"{group}.jpg", dpi=150, facecolor="white")
        plt.close(fig)
