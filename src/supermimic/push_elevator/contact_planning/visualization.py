"""GeCCo-style contact goals as render-only MuJoCo scene overlays."""

import subprocess
import time
from queue import SimpleQueue
from threading import enumerate as running_threads

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from ..scene import LEGS

COLORS = ((0.12, 0.55, 1.0), (1.0, 0.49, 0.12), (0.16, 0.77, 0.30), (0.68, 0.33, 0.98))
MODES = ("UNLOAD", "SWING", "LOAD")


def _geom(scene, kind, point, radius, rgba):
    if scene.ngeom >= scene.maxgeom:
        return None
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(geom, kind, np.full(3, radius), point, np.eye(3).ravel(), rgba)
    scene.ngeom += 1
    return geom


def _sphere(scene, point, radius, rgba):
    return _geom(scene, mj.mjtGeom.mjGEOM_SPHERE, point, radius, rgba)


def draw_goals(
    scene,
    plant,
    current,
    following,
    mask,
    *,
    measured=None,
    previous=None,
    show_current=True,
    show_future=True,
):
    feet = plant.data.geom_xpos[plant.foot]
    for leg, color in enumerate(COLORS):
        if previous is not None:
            prior = previous.contact_positions[leg]
            if (
                previous.contact_mask[leg]
                and np.linalg.norm(prior - current.contact_positions[leg]) > 0.015
            ):
                _sphere(scene, prior, 0.012, (*color, 0.20))
        point = current.contact_positions[leg]
        if show_current and mask[leg]:
            _sphere(scene, point, 0.028, (*color, 0.82))
            rgba = (*color, 0.63)
            kind = mj.mjtGeom.mjGEOM_CAPSULE
            geom = _geom(scene, kind, point, 0.003, rgba)
            if geom is not None:
                mj.mjv_connector(geom, kind, 0.003, feet[leg], point)
            normals = getattr(current, "contact_normals", None)
            if normals is not None:
                arrow = mj.mjtGeom.mjGEOM_ARROW
                geom = _geom(scene, arrow, point, 0.004, (*color, 0.95))
                if geom is not None:
                    mj.mjv_connector(geom, arrow, 0.004, point, point + 0.085 * normals[leg])
        next_point = following.contact_positions[leg]
        if (
            show_future
            and following.contact_mask[leg]
            and (not mask[leg] or np.linalg.norm(next_point - point) > 0.015)
        ):
            _sphere(scene, next_point, 0.031, (*color, 0.32))
        loaded = measured is not None and measured[leg]
        _sphere(scene, feet[leg], 0.014 if loaded else 0.010, (*color, 1.0))


def camera(camera, plant, index):
    x = float(plant.data.qpos[0])
    camera.lookat[:] = [min(-0.10, x + 0.22), -0.05, 0.32]
    camera.azimuth = (90, 45)[index]
    camera.elevation = (-10, -20)[index]
    camera.distance = 1.63 if x < -0.52 else 1.47


def status_label(row):
    phase = "HOLD" if row["phase_index"] is None else MODES[row["phase_index"]]
    feet = "/".join(
        name if active else "--" for name, active in zip(LEGS, row["contact_actual"], strict=True)
    )
    return (
        f"PHYSICS  {row['time_s']:5.2f}s   EDGE {row['edge_index'] + 1}  {phase}"
        f"   CONTACT {feet}   {row['status'].upper()}"
    )


def render_frame(
    plant, renderer, current, following, mask, label, index, *, measured=None, previous=None
):
    cam = mj.MjvCamera()
    camera(cam, plant, index)
    renderer.update_scene(plant.data, camera=cam)
    renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
    draw_goals(
        renderer.scene, plant, current, following, mask, measured=measured, previous=previous
    )
    frame = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(frame)
    draw.rectangle((0, 0, frame.width, 24), fill=(24, 29, 40))
    draw.text((9, 5), label, fill="white")
    return frame


def _encode(path, frames, fps):
    with subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "640x400",
            "-framerate",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-crf",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    ) as process:
        for frame in frames:
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError(f"ffmpeg failed writing {path}")


def render_result(plant, edges, rows, validated, hold_rows, output, *, views=("side", "oblique")):
    """Render saved physics frames on a scratch plant, including the failed final state."""
    figure_dir, video_dir = output / "figures", output / "videos"
    for directory in (figure_dir, video_dir):
        directory.mkdir(parents=True, exist_ok=True)
    with mj.Renderer(plant.model, height=400, width=640) as renderer:
        nodes = [edges[0].start, *[edge.end for edge in edges]]
        samples = np.unique(
            np.r_[
                0,
                len(nodes) // 3,
                len(nodes) * 2 // 3,
                max(0, len(nodes) - 4),
                len(nodes) - 3,
                len(nodes) - 2,
                len(nodes) - 1,
            ]
        ).clip(0, len(nodes) - 1)
        canvas = Image.new("RGB", (1280, 400 * ((len(samples) + 1) // 2)), "#181d28")
        for panel, i in enumerate(samples):
            current = nodes[i]
            plant.place(current.pose)
            image = render_frame(
                plant,
                renderer,
                current,
                nodes[min(i + 1, len(nodes) - 1)],
                current.contact_mask,
                f"PLANNING PREVIEW  CONTACT SET {i}",
                1,
            )
            canvas.paste(image, (panel % 2 * 640, panel // 2 * 400))
        canvas.save(figure_dir / "contact_sequence_preview.jpg", quality=90)

        def execution_frame(row, index):
            plant.place(np.asarray(row["pose"]))
            i = min(row["edge_index"], len(edges) - 1)
            edge = edges[i]
            current = edge.end if row["phase_index"] in (None, 2) else edge.start
            return render_frame(
                plant,
                renderer,
                current,
                edge.end,
                row["target_valid"],
                status_label(row),
                index,
                measured=row["contact_actual"],
                previous=edges[i - 1].start if i else None,
            )

        for view, name in enumerate(("side", "oblique")):
            if name not in views:
                continue
            if rows:
                contact_frame = max(
                    rows,
                    key=lambda row: (
                        np.count_nonzero(
                            np.asarray(row["force_wall"][:2])
                            >= plant.physics["minimum_normal_force"]
                        )
                        * 1000
                        + sum(row["force_wall"][:2])
                    ),
                )
                if max(contact_frame["force_wall"][:2]) >= plant.physics["minimum_normal_force"]:
                    execution_frame(contact_frame, view).save(
                        figure_dir / f"execution_wall_contact_{name}.jpg", quality=90
                    )
                execution_frame(rows[-1], view).save(
                    figure_dir / f"execution_end_{name}.jpg", quality=90
                )
                subsample = sorted({*range(0, len(rows), 5), len(rows) - 1})
                _encode(
                    video_dir / f"execution_{name}.mp4",
                    (execution_frame(rows[i], view) for i in subsample),
                    10,
                )
            if hold_rows:
                last = hold_rows[-1]
                plant.place(np.asarray(last["pose"]))
                label = f"FREE-BASE RELEASE  {last['time_s']:.2f}s    WALL HOLD"
                render_frame(
                    plant,
                    renderer,
                    validated,
                    validated,
                    validated.contact_mask,
                    label,
                    view,
                    measured=last["contact_actual"],
                ).save(figure_dir / f"validated_hold_{name}.jpg", quality=90)
        if hold_rows:

            def hold_frames():
                for row in hold_rows[::5]:
                    plant.place(np.asarray(row["pose"]))
                    yield render_frame(
                        plant,
                        renderer,
                        validated,
                        validated,
                        validated.contact_mask,
                        f"FREE-BASE RELEASE  {row['time_s']:.2f}s   STABLE {row['stable']}",
                        1,
                        measured=row["contact_actual"],
                    )

            _encode(video_dir / "validated_hold.mp4", hold_frames(), 10)


def viewer(plant, edges, *, run=None, autoplay_preview=False):
    from mujoco import viewer as mj_viewer

    commands = SimpleQueue()
    title = "PHYSICAL EXECUTION" if run else "KINEMATIC CONTACT SEQUENCE PREVIEW"
    print(title, flush=True)
    print(
        "Space pause, R restart, Left/Right stage, N single step, C current, F future, V view",
        flush=True,
    )
    i = 0
    view = 0
    paused = not run and not autoplay_preview
    show_current = show_future = True
    single = False
    last = None
    preview_time = time.monotonic()
    if not run:
        plant.place(edges[0].start.pose)
    existing_threads = set(running_threads())
    with mj_viewer.launch_passive(plant.model, plant.data, key_callback=commands.put) as display:
        # On Linux the passive viewer owns a daemon thread with the GL context.
        # Let it finish destroying the context before its model or process exits.
        display_threads = [
            thread
            for thread in running_threads()
            if thread not in existing_threads and "_launch_internal" in thread.name
        ]
        while display.is_running():
            start = time.monotonic()
            with display.lock():
                while not commands.empty():
                    key = commands.get()
                    if key == 32:
                        paused = not paused
                    elif key == ord("R"):
                        if run:
                            run.restart()
                            last = None
                        else:
                            i = 0
                    elif key in (262, 263) and not run:
                        i = int(np.clip(i + (1 if key == 262 else -1), 0, len(edges)))
                        paused = True
                    elif key == ord("N"):
                        single = True
                    elif key == ord("C"):
                        show_current = not show_current
                    elif key == ord("F"):
                        show_future = not show_future
                    elif key == ord("V"):
                        view = (view + 1) % 3
                if run:
                    if run.status == "running" and (single or not paused):
                        last = run.step()
                    current, following, mask = run.targets()
                    caption = status_label(last) if last else title
                    actual = None if last is None else last["contact_actual"]
                    prior = edges[run.index - 1].start if run.index else None
                else:
                    if single or (not paused and start - preview_time >= 1.0):
                        i = (i + 1) % (len(edges) + 1)
                        preview_time = start
                    current = edges[i].start if i < len(edges) else edges[-1].end
                    following = edges[min(i, len(edges) - 1)].end
                    plant.place(current.pose)
                    mask, actual = current.contact_mask, None
                    caption = f"KINEMATIC PREVIEW   CONTACT SET {i}/{len(edges)}"
                    prior = edges[i - 1].start if i else None
                single = False
                display.user_scn.ngeom = 0
                draw_goals(
                    display.user_scn,
                    plant,
                    current,
                    following,
                    mask,
                    measured=actual,
                    previous=prior,
                    show_current=show_current,
                    show_future=show_future,
                )
                if view < 2:
                    camera(display.cam, plant, view)
            display.set_texts((None, None, caption, "PAUSED" if paused else ""))
            display.sync(state_only=True)
            time.sleep(max(0, plant.dt - (time.monotonic() - start)))
    for thread in display_threads:
        thread.join(timeout=2.0)
