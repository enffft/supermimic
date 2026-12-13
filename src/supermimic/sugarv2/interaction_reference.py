"""Physical scene and reference contracts for AMP-LOCO-M1 interaction archives."""

import json
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from supermimic.sugarv2.ball_task import reference_joints
from supermimic.sugarv2.control import TCP_BODY

DT = .02
# MuJoCo 3.11's native EPA horizon can overflow (google-deepmind/mujoco#3646).
USE_LIBCCD = mujoco.__version__.startswith("3.11.")
TASKS = {
    "door_open": 192, "drawer_open": 160, "floor_to_table": 128, "table_transfer": 96,
    "table_to_floor": 80, "bottle_reorientation": 96, "object_collection": 96,
    "ball_collection": 64, "object_push": 56, "button_press": 56,
}
GRASP, HANDLE, PUSH, BUTTON = range(4)
ARTICULATION = {
    "button_0": (.045, .6, 90., .04),
    "button_1": (.045, .6, 90., .04),
    "drawer": (.65, 2., 0., .15),
    "door": (1.20, .12, 0., .035),
}


@dataclass(frozen=True)
class Target:
    body: str
    geom: str
    kind: int
    impact: int
    start: int
    release: int
    anchor: np.ndarray
    initial: np.ndarray
    goal: np.ndarray
    joint: str | None = None
    travel: float = 1.
    radius: float = 0.


@dataclass
class Clip:
    episode: str
    path: Path
    scene: dict
    root: np.ndarray
    joints: np.ndarray
    velocities: np.ndarray
    tcp: np.ndarray
    ball: np.ndarray
    attached: np.ndarray
    slot: np.ndarray
    progress: np.ndarray
    targets: tuple[Target, ...]
    origin: np.ndarray


def _body_name(name, ball_scene):
    return name if ball_scene else f"entity_{name}"


def load_clip(path):
    scene = json.loads((path / "scene.json").read_text())
    events = json.loads((path / "events.json").read_text())
    ball_scene = "balls" in scene
    file = path / ("episode.npz" if ball_scene else "reference.npz")
    targets = []
    with np.load(file, allow_pickle=False) as clip:
        length = len(clip["time"])
        if not np.allclose(np.diff(clip["time"]), DT, atol=1e-5):
            raise ValueError(f"Expected a 50 Hz archive at {file}")
        root = np.column_stack([clip[key] for key in ("base_pos", "base_quat", "base_lin_vel", "base_ang_vel")])
        joints, velocities = reference_joints(clip, slice(None), length)
        velocities[:, -2:] = clip["gripper_qd"]
        tcp = clip["ee_pose_reference_world"][:, :3].copy()
        if ball_scene:
            entities = scene["balls"]
            names = [f"ball_{x['id']}" for x in entities]
            positions = clip["ball_reference_positions"].copy()
            origin = np.asarray(scene["basket_pose"][:3], dtype=float)
            progress = np.zeros((length, len(names)))
        else:
            entities = scene["movable_objects"] + scene["articulated_objects"]
            names = [x["entity_id"] for x in entities]
            ids = clip["object_ids"].tolist()
            order = [ids.index(name) for name in names]
            object_pose = clip["object_reference_poses"][:, order]
            positions = object_pose[..., :3].copy()
            progress = clip["object_joint_reference_positions"][:, order].copy()
            origin = np.array(scene["task_goals"][0]["pose"][:3], dtype=float)
        origin[2] = scene["floor_height"]
        slot = np.zeros(length, dtype=np.int64)
        intervals = []
        for i, (name, entity) in enumerate(zip(names, entities, strict=True)):
            matching = [e for e in events if name == (
                f"ball_{e.get('ball_id')}" if ball_scene else e.get("object_id"))]
            when = {e["name"]: int(e["frame"]) for e in matching}
            start = when.get("grasp_start", when.get("contact"))
            if start is None or "release" not in when:
                raise ValueError(f"Incomplete contact events for {name} in {file}")
            onset = when.get("prepare", when.get("pregrasp", when.get("precontact", start)))
            established = when.get("grasp_end", start)
            release = min(when["release"], length - 1)
            # The actor's legacy jaw output is an absolute per-finger command.
            # The planned open trigger is the first opening change, not the detach event.
            jaw = joints[:, -2:].mean(1)
            moving_open = np.flatnonzero((jaw[1:] > jaw[:-1] + 2e-5) &
                                         (np.arange(1, length) >= established) &
                                         (np.arange(1, length) <= release))
            if len(moving_open):
                release = int(moving_open[0]) + 1
            kind = GRASP
            joint = None
            radius = 0.
            anchor = np.zeros(3)
            travel = 1.
            body = _body_name(name, ball_scene)
            if ball_scene:
                initial = np.asarray(entity["position"], dtype=float)
                goal = np.r_[positions[-1, i], 1., 0., 0., 0.]
                geom = body
                radius = entity["radius"]
            else:
                initial = np.asarray(entity["pose"][:3], dtype=float)
                goal = np.asarray(next(g["pose"] for g in scene["task_goals"] if g["entity_id"] == name))
                subpart = entity.get("site_part", "object")
                geom = f"{body}:{subpart}"
                if "joint" in entity:
                    kind = BUTTON if name.startswith("button") else HANDLE
                    joint, travel = name, entity["joint"]["target"]
                    anchor = np.asarray(entity.get("interaction_site", (0, 0, 0))[:3], dtype=float)
                    initial = initial + Rotation.from_quat(entity["pose"][3:], scalar_first=True).apply(anchor)
                    positions[:, i] += Rotation.from_quat(object_pose[:, i, 3:], scalar_first=True).apply(anchor)
                    progress[:, i] /= travel
                elif name == "push_block":
                    kind = PUSH
            targets.append(Target(body, geom, kind, start, established, release, anchor, initial, goal, joint,
                                  travel, radius))
            intervals.append((onset, i))
        slot[:] = min(intervals)[1]
        for start, idx in sorted(intervals):
            slot[start:] = idx
        rows = np.arange(length)
        attached = np.zeros(length, dtype=np.float32)
        for i, target in enumerate(targets):
            attached[(slot == i) & (rows >= target.start) & (rows < target.release)] = (
                target.kind in (GRASP, HANDLE))
        root[:, :3] -= origin
        return Clip(path.name, path, scene, root, joints, velocities, tcp - origin,
                    positions[rows, slot] - origin, attached, slot, progress[rows, slot], tuple(targets), origin)


def _numbers(values):
    return " ".join(str(x) for x in values)


def build_scene(clip, robot_xml: Path, output: Path, *, assist_constraints=True, contact_sensors=(), basket_collision_sensors=()):
    # Reuse the archive's actual collision geometry and the tested original
    # UniLab robot. The AMP functions only instantiate the scene geometry.
    from tools.ball_collection.scene import add_ball_scene
    from tools.interaction_generation.scene import add_entities

    root = ET.parse(robot_xml).getroot()
    if USE_LIBCCD:
        option = root.find("option")
        if option is None:
            option = ET.SubElement(root, "option")
        flag = option.find("flag")
        if flag is None:
            flag = ET.SubElement(option, "flag")
        flag.set("nativeccd", "disable")
    compiler = root.find("compiler")
    for mesh in root.findall("asset/mesh"):
        mesh.set("file", str(robot_xml.resolve().parent / compiler.get("meshdir", "") / mesh.get("file")))
    compiler.attrib.pop("meshdir", None)
    for tag in ("sensor", "keyframe", "size", "statistic", "equality"):
        child = root.find(tag)
        if child is not None:
            root.remove(child)
    world = root.find("worldbody")
    for name in ("ball/ball", "basket"):
        body = world.find(f"body[@name='{name}']")
        if body is not None:
            world.remove(body)
    world.find(".//geom[@name='terrain']").set("pos", _numbers([0, 0, clip.scene["floor_height"]]))
    if "balls" in clip.scene:
        add_ball_scene(world, clip.scene)
        for ball in clip.scene["balls"]:
            name = f"ball_{ball['id']}"
            body = world.find(f"body[@name='{name}']")
            del body.attrib["mocap"]
            ET.SubElement(body, "freejoint", name=name)
            body.find("geom").attrib.update(conaffinity="5", friction=".8 .01 .001")
        for geom in world.findall("geom"):
            if geom.get("name", "").startswith("basket_"):
                geom.set("conaffinity", "5")
    else:
        add_entities(world, clip.scene, root.find("asset"))
        for entity in clip.scene["movable_objects"] + clip.scene["articulated_objects"]:
            name = entity["entity_id"]
            body = world.find(f"body[@name='entity_{name}']")
            del body.attrib["mocap"]
            geoms = [geom for geom in body.findall("geom") if geom.get("contype") == "4"]
            if "joint" in entity:
                mass, damping, stiffness, frictionloss = ARTICULATION[name]
                joint = entity["joint"]
                if joint["initial"] != 0:
                    raise ValueError(f"Expected zero-initialized articulation in {clip.path}")
                ET.SubElement(body, "joint", name=name,
                              type="slide" if joint["type"] == "prismatic" else "hinge",
                              axis=_numbers(joint["axis"]), range=_numbers(joint["limits"]),
                              solreflimit=".01 1", solimplimit=".99 .999 .001",
                              damping=str(damping), stiffness=str(stiffness), frictionloss=str(frictionloss))
            else:
                mass = entity["mass"]
                ET.SubElement(body, "freejoint", name=name)
            for geom in geoms:
                geom.attrib.update(mass=str(mass / len(geoms)), friction=f"{entity.get('friction', .8)} .01 .001")
    sensors = ET.SubElement(root, "sensor")
    for name, geom1, geom2 in contact_sensors:
        ET.SubElement(sensors, "contact", name=name, geom1=geom1, geom2=geom2, data="found", reduce="mindist", num="1")
    for name, geom in basket_collision_sensors:
        ET.SubElement(sensors, "contact", name=name, subtree1="robot/BASE_LINK", geom2=geom,
                      data="found", reduce="mindist", num="1")
    equality = ET.SubElement(root, "equality")
    for i, target in enumerate(clip.targets):
        for j, pad in enumerate(("piper_x_link7_pad", "piper_x_link8_pad")):
            ET.SubElement(sensors, "contact", name=f"grip_{i}_{j}", geom1=f"robot/{pad}", geom2=target.geom,
                          data="force", reduce="maxforce", num="1")
        if target.radius:
            ET.SubElement(sensors, "contact", name=f"floor_{i}", geom1=target.geom, geom2="basket_0",
                          data="found", reduce="mindist", num="1")
        if assist_constraints and target.kind in (GRASP, HANDLE):
            ET.SubElement(equality, "connect", name=f"hold_{i}", body1=f"robot/{TCP_BODY}", body2=target.body,
                          anchor="0 0 0", active="false", solref=".015 1")
    ET.ElementTree(root).write(output, encoding="unicode")


def holdouts(archive):
    """Prefer archived geometric variants and disclose the fixed-scene fallbacks."""
    locations = ("natural_variations_20261130", "dynamic_variations_20261129", "randomized_20261128")
    rows = []
    for task in TASKS:
        for seed in (43, 44):
            candidates = [archive / location / f"seed_{seed}" / task for location in locations]
            path = next((p for p in candidates if (p / "scene.json").is_file()), None)
            if path is not None:
                rows.append((task, path, f"variant_{seed}", (0., 0., 0.)))
        if not any(name == task for name, _, _, _ in rows):
            path = archive / "natural_20261130" / task
            for j, offset in enumerate(((.035, -.025, .06), (-.025, .035, -.06)), 1):
                rows.append((task, path, f"reset_offset_{j}", offset))
    return rows
