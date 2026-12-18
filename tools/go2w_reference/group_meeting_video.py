"""Replay recorded Go2W physics states in synchronized, fixed-camera MuJoCo panels."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco

PANEL = 960
HEIGHT = 1080
TOP = 60
COLORS = {"external": (.88, .40, .10, 1.), "ours": (.00, .57, .53, 1.)}
LABELS = {
    "figure8": ("01_figure8_comparison", "Figure-eight trajectory"),
    "mixed": ("02_mixed_motion_comparison", "Mixed planar motion and yaw"),
    "low_speed_lateral": ("03_low_speed_lateral", "vy = 0.05 m/s"),
    "low_speed_stairs": ("04_low_speed_stairs", "20 cm Stairs | vx = 0.10 m/s"),
}


def camera_for(case, model, states, reference):
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    paths = [d["actual_pose"][:, :2] for d in states.values()]
    stairs = case == "low_speed_stairs" or case.startswith("stair")
    if not stairs:
        paths.append(reference[:, :2])
    points = np.vstack(paths)
    bounds = np.array([points.min(0), points.max(0)])
    center = bounds.mean(0)
    span = max(np.ptp(bounds, axis=0))
    z = float(next(iter(states.values()))["origin"][2])
    if stairs:
        # Keep the entire traversed stair flight, approach, and landing in frame.
        camera.azimuth, camera.elevation = 62., -35.
        camera.lookat[:] = (*center, z + .70)
        camera.distance = max(5.1, (span + 1.4) * 1.16)
        if case.startswith("stair"):
            camera.elevation = -42.
            camera.lookat[2] = z + .45
            camera.distance = max(3.8, (span + 1.2) * 1.35)
    else:
        camera.azimuth = 90.
        camera.elevation = -58. if case == "low_speed_lateral" else -89.0
        camera.lookat[:] = (*center, z + .02)
        # Orthographic free camera uses distance and the global vertical FOV.
        margin = 1.30 if case == "low_speed_lateral" else 1.15
        camera.distance = margin * (span + 1.15) / (2 * np.tan(np.radians(model.vis.global_.fovy/2)))
    camera.orthographic = 1
    return camera


def add_polyline(scene, points, rgba, radius, dashed=False):
    if len(points) < 2:
        return
    for i, (a, b) in enumerate(zip(points[:-1], points[1:])):
        if dashed and i % 3 == 2:
            continue
        if np.linalg.norm(b-a) < 1.e-5:
            continue
        if scene.ngeom == scene.maxgeom:
            raise RuntimeError("Trajectory exceeds visual geometry capacity")
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE,
                            np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, dtype=np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius,
                            np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
        geom.shininess = 0.
        geom.specular = 0.
        scene.ngeom += 1


def sampled_path(pose, height, stride=10):
    indices = np.unique(np.r_[np.arange(0, len(pose), stride), len(pose)-1])
    return np.column_stack((pose[indices, :2], np.full(len(indices), height)))


def template(condition, labels):
    width = PANEL * len(labels)
    image = Image.new("RGB", (width, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf", 34)
    small = ImageFont.truetype("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf", 28)
    for j, label in enumerate(labels):
        x = PANEL * (j + .5)
        draw.text((x, TOP/2), label, font=font, fill="#252525", anchor="mm")
    draw.text((width/2, TOP+PANEL+(HEIGHT-TOP-PANEL)/2), condition, font=small,
              fill="#333333", anchor="mm")
    return np.asarray(image).copy()


THREE_LABELS = {
    "irregular_loop": ("01_irregular_loop_comparison", "Irregular closed loop"),
    "figure8": ("02_figure8_comparison", "Figure-eight trajectory"),
    "low_speed_lateral": LABELS["low_speed_lateral"],
    "low_speed_stairs": LABELS["low_speed_stairs"],
    "stair12_up_vy015": ("05_stair12_lateral", "12 cm Stairs | vy = 0.15 m/s after 4 s approach"),
    "stair16_up_vy015": ("06_stair16_lateral", "16 cm Stairs | vy = 0.15 m/s after 4 s approach"),
    "stair12_up_wz030": ("07_stair12_rotation", "12 cm Stairs | wz = 0.30 rad/s after 4 s approach"),
    "stair16_up_wz030": ("08_stair16_rotation", "16 cm Stairs | wz = 0.30 rad/s after 4 s approach"),
}
THREE_COLORS = {"uw_rl_mjlab": COLORS["external"], "go2w_supermimic": (.16,.39,.77,1.), "Ours": COLORS["ours"]}


class Playback:
    def __init__(self, output, case, three_policies=False):
        self.case = case
        self.colors = THREE_COLORS if three_policies else COLORS
        self.methods = tuple(self.colors)
        self.width = PANEL * len(self.methods)
        labels = THREE_LABELS if three_policies else LABELS
        self.states = {method: dict(np.load(output / "data" / f"{case}_{method}.npz")) for method in self.methods}
        commands = np.genfromtxt(output / "data" / f"{case}_commands.csv", delimiter=",", names=True)
        self.reference = np.column_stack([commands[f"reference_{axis}"] for axis in ("x", "y", "yaw")])
        self.model = mujoco.MjModel.from_binary_path(str(output / "data" / f"{case}_scene.mjb"))
        self.model.vis.global_.offwidth = PANEL
        self.model.vis.global_.offheight = PANEL
        # Render-only headlight adjustment keeps the native silver meshes readable.
        self.model.vis.headlight.ambient[:] = (.3, .3, .3)
        self.model.vis.headlight.diffuse[:] = (.55, .55, .55)
        self.model.vis.headlight.specular[:] = (.08, .08, .08)
        self.data = mujoco.MjData(self.model)
        self.camera = camera_for(case, self.model, self.states, self.reference)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = (1, 1, 1, 0, 0, 0)
        self.option.sitegroup[:] = 0
        self.renderer = mujoco.Renderer(self.model, height=PANEL, width=PANEL)
        self.canvas = template(labels[case][1], self.methods if three_policies else ("External PPO", "Ours"))
        self.duration = max(float(s["time"][-1]) for s in self.states.values())
        self.metadata = {"lookat": self.camera.lookat.tolist(), "distance": self.camera.distance,
                         "azimuth": self.camera.azimuth, "elevation": self.camera.elevation,
                         "orthographic": bool(self.camera.orthographic)}

    def panel(self, method, time):
        s = self.states[method]
        i = min(round(time/.02), len(s["time"])-1)
        self.data.qpos[:] = s["robot_qpos"][i]
        self.data.qvel[:] = s["robot_qvel"][i]
        self.data.time = float(s["time"][i])
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, self.camera, self.option)
        if self.case != "low_speed_stairs" and not self.case.startswith("stair"):
            z = float(s["origin"][2]) + .021
            reference = self.reference
            add_polyline(self.renderer.scene, sampled_path(reference, z, stride=12),
                         (.20, .20, .20, 1.), .008, dashed=True)
            add_polyline(self.renderer.scene, sampled_path(s["actual_pose"][:i+1], z+.006),
                         self.colors[method], .013)
        return self.renderer.render()

    def frame(self, time):
        frame = self.canvas.copy()
        for j, method in enumerate(self.methods):
            frame[TOP:TOP+PANEL, j*PANEL:(j+1)*PANEL] = self.panel(method, time)
        # Adjacent scenes meet at a narrow neutral seam.
        for j in range(1, len(self.methods)):
            frame[TOP:TOP+PANEL, j*PANEL-1:j*PANEL+1] = 248
        return frame

    def close(self):
        self.renderer.close()


def encode(playback, destination, fps):
    frames = int(np.ceil(playback.duration*fps - 1e-7))
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-n",
               "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{playback.width}x{HEIGHT}",
               "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "19", "-threads", "4", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(destination)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for index in range(frames):
            # End-of-frame sample retains the terminal state in the last video frame.
            time = min((index+1)/fps, playback.duration)
            process.stdin.write(playback.frame(time).tobytes())
            if (index+1) % (fps*10) == 0:
                print(f"{destination.name}: {index+1}/{frames}", flush=True)
        process.stdin.close()
        if process.wait() != 0:
            raise subprocess.CalledProcessError(process.returncode, command)
    except BaseException:
        process.kill()
        process.wait()
        raise
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--case", required=True, choices=sorted(set(LABELS) | set(THREE_LABELS)))
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--three-policies", action="store_true")
    parser.add_argument("--fps", type=int, choices=(25, 50), default=25)
    args = parser.parse_args()
    labels = THREE_LABELS if args.three_policies else LABELS
    if args.case not in labels:
        parser.error("Case does not belong to selected playback protocol")
    playback = Playback(args.output, args.case, args.three_policies)
    stem = labels[args.case][0]
    try:
        if args.preview:
            # Inspect three synchronized moments, including the final recorded state.
            for suffix, t in (("start", 0.), ("middle", min(.45*playback.duration, 22.)), ("end", playback.duration)):
                path = args.output / "previews" / f"{stem}_{suffix}.png"
                Image.fromarray(playback.frame(t)).save(path)
            print(playback.metadata, flush=True)
        else:
            destination = args.output / "videos" / (stem + ".mp4")
            frames = encode(playback, destination, args.fps)
            meta = dict(playback.metadata, fps=args.fps, frames=frames,
                        simulation_duration_s=playback.duration, early_completion="hold final recorded state")
            (args.output / "data" / f"{args.case}_video.json").write_text(json.dumps(meta, indent=2) + "\n")
    finally:
        playback.close()


if __name__ == "__main__":
    main()
