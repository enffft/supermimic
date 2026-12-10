"""Frozen scene and an MJCF view of the repository's combined training URDF."""

import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from tools.motion_generation.m1_kinematics import DEFAULT_URDF_PATH
from tools.motion_generation.robot_visuals import visual_urdf_xml

from .robot_description import ROOT, robot_description

LEGS = ("FAR", "FBL", "RAR", "RBL")
LEG_NAMES = tuple(f"{leg}_{joint}_JOINT" for leg in LEGS for joint in ("ABAD", "HIP", "KNEE"))
WHEEL_NAMES = tuple(f"{leg}_FOOT_JOINT" for leg in LEGS)
ARM_NAMES = tuple(f"piper_x_joint{i}" for i in range(1, 7))
FINGER_NAMES = ("piper_x_joint7", "piper_x_joint8")
FINGER_LINKS = ("piper_x_link7", "piper_x_link8")
FINGER_TRAVEL = .05
TOOL = "piper_x_gripper_base"
HOME_LEG = np.array([0, 1.1, -2, 0, 1.1, -2, 0, -1.1, 2, 0, -1.1, 2.])
HOME_ARM = np.array([0, .8, -.4, .3, 0, 3.04])
UP = np.array([0., 0., 1.])
MAX_BALLS = 6


def numbers(values):
    return " ".join(map(str, values))


def origin(element):
    node = element.find("origin")
    attrs = {} if node is None else node.attrib
    return (np.fromstring(attrs.get("xyz", "0 0 0"), sep=" "),
            Rotation.from_euler("xyz", np.fromstring(attrs.get("rpy", "0 0 0"), sep=" ")))


def wxyz(rotation):
    return rotation.as_quat()[..., [3, 0, 1, 2]]


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def freeze(config):
    if not isinstance(config["ball_count"], int) or not 1 <= config["ball_count"] <= MAX_BALLS:
        raise ValueError(f"ball_count must be an integer between 1 and {MAX_BALLS}")
    rng = np.random.default_rng(config["seed"])
    r = config["ball_diameter"] / 2
    basket = np.asarray(config["basket_xy"])
    balls = []
    for xy in rng.uniform(config["field_min"], config["field_max"], size=(128, 2)):
        if (np.linalg.norm(xy) < 1.15 or np.linalg.norm(xy - basket) < 1.25
                or any(np.linalg.norm(xy - prior["position"][:2]) < .68 for prior in balls)):
            continue
        balls.append({"id": len(balls), "position": [*xy, config["floor_height"] + r], "radius": r})
        if len(balls) == config["ball_count"]:
            break
    if len(balls) != config["ball_count"]:
        raise ValueError("Cannot fit the requested balls into the scene")
    return {"seed": config["seed"], "balls": balls, "ball_mass": config["ball_mass"],
            "floor_height": config["floor_height"], "robot_initial_pose": [0., 0., config["floor_height"] + config["stand_height"], 1., 0., 0., 0.],
            "basket_pose": [*basket, config["floor_height"], 1., 0., 0., 0.],
            "basket_inner_size": config["basket_inner_size"],
            "basket_height": config["basket_height"], "basket_thickness": config["basket_thickness"],
            "task_order": []}


@lru_cache(maxsize=96)
def load_mesh(path):
    if path.suffix.lower() == ".dae":
        return trimesh.load(str(path), force="scene", process=False).to_geometry()
    return trimesh.load(str(path), force="mesh", process=False)


def mesh_path(node, urdf=DEFAULT_URDF_PATH):
    return (urdf.parent / node.get("filename")).resolve()


def cluster_visual_mesh(vertices, faces, scale):
    """Reduce densely triangulated display meshes with 5 mm spatial cells."""
    if len(faces) <= 2500:
        return vertices, faces
    cells = np.floor(vertices * scale / .005).astype(np.int32)
    _, indices = np.unique(cells, axis=0, return_inverse=True)
    counts = np.bincount(indices)
    points = np.column_stack([np.bincount(indices, weights=axis) / counts for axis in vertices.T])
    faces = indices[faces]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    _, unique = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    return points, faces[np.sort(unique)]


def add_ball_scene(world, scene):
    bx, by, bz = scene["basket_pose"][:3]
    hx, hy = np.asarray(scene["basket_inner_size"]) / 2
    height, thickness = scene["basket_height"], scene["basket_thickness"]
    boxes = [([bx, by, bz + thickness / 2], [hx + thickness, hy + thickness, thickness / 2])]
    for side in (-1, 1):
        boxes.extend([
            ([bx + side * (hx + thickness / 2), by, bz + height / 2], [thickness / 2, hy, height / 2]),
            ([bx, by + side * (hy + thickness / 2), bz + height / 2], [hx + thickness, thickness / 2, height / 2]),
        ])
    for i, (position, halfsize) in enumerate(boxes):
        ET.SubElement(world, "geom", name=f"basket_{i}", type="box", pos=numbers(position),
                      size=numbers(halfsize), rgba=".12 .54 .77 1", contype="2", conaffinity="1")
    for ball in scene["balls"]:
        body = ET.SubElement(world, "body", name=f"ball_{ball['id']}", mocap="true",
                             pos=numbers(ball["position"]))
        r = ball["radius"]
        ET.SubElement(body, "geom", name=body.get("name"), type="sphere", size=str(r),
                      rgba=".45 .87 .12 1", contype="4", conaffinity="1")
        inertia = .4 * scene["ball_mass"] * r**2
        ET.SubElement(body, "inertial", pos="0 0 0", mass=str(scene["ball_mass"]),
                      diaginertia=numbers([inertia] * 3))


def build_model(scene, *, lightweight_visuals=False, render_quality="standard", audit_model=False):
    """Preserve joint/link frames, visual origins, colors and separate collision geoms."""
    spec = robot_description(scene.get("robot_id", "m1"))
    audited_visuals = set(spec.wheel_links) | set(spec.finger_links)
    urdf_xml, _ = visual_urdf_xml(spec.urdf)
    urdf = ET.fromstring(urdf_xml)
    root = ET.Element("mujoco", model=spec.name)
    ET.SubElement(root, "compiler", angle="radian", inertiafromgeom="false",
                  balanceinertia="true", boundinertia="0.00000001")
    option = ET.SubElement(root, "option")
    ET.SubElement(option, "flag", filterparent="disable")
    visual = ET.SubElement(root, "visual")
    high = render_quality == "high"
    ET.SubElement(visual, "global", offwidth="1600" if high else "960", offheight="900" if high else "600")
    presentation = scene.get("visualization", {}).get("style") == "presentation"
    ET.SubElement(visual, "quality", shadowsize="4096" if high else "2048" if presentation else "1024",
                  offsamples="4" if high else "0")
    assets = ET.SubElement(root, "asset")
    if presentation:
        ET.SubElement(visual, "headlight", ambient=".10 .10 .10", diffuse=".25 .25 .25" if high else ".18 .18 .18",
                      specular=".08 .08 .08")
        ET.SubElement(assets, "texture", type="skybox", builtin="gradient",
                      rgb1=".72 .74 .76", rgb2=".82 .81 .79", width="128", height="768")
        ET.SubElement(assets, "material", name="floor_mat", rgba=".64 .62 .59 1",
                      specular=".08", shininess=".12")
    else:
        ET.SubElement(assets, "texture", name="floor_tex", type="2d", builtin="checker",
                      rgb1=".19 .23 .26", rgb2=".23 .27 .30", width="128", height="128")
        ET.SubElement(assets, "material", name="floor_mat", texture="floor_tex", texrepeat="1 1", texuniform="true")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 -2 4", dir="0 .4 -1", directional="true",
                  ambient=".12 .12 .12" if presentation else ".36 .36 .36",
                  diffuse=".44 .44 .44" if presentation else ".85 .85 .85")
    ET.SubElement(world, "light", pos="3 2 4", dir="-.5 -.4 -1", directional="true",
                  diffuse=".23 .23 .23" if presentation else ".4 .4 .4", castshadow="false")
    floor = scene["floor_height"]
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 .5",
                  pos=numbers([0, 0, floor]), material="floor_mat", contype="2", conaffinity="1")
    if "balls" in scene:
        add_ball_scene(world, scene)
    else:
        from tools.interaction_generation.scene import add_entities
        add_entities(world, scene, assets)

    links = {link.get("name"): link for link in urdf.findall("link")}
    joints = {joint.find("child").get("link"): joint for joint in urdf.findall("joint")}
    children = {name: [] for name in links}
    for name, joint in joints.items():
        children[joint.find("parent").get("link")].append(name)
    files = {}
    mesh_names = {}

    def geometry(node, kind):
        shape = next(iter(node.find("geometry")))
        if shape.tag == "mesh":
            path = mesh_path(shape, spec.urdf)
            scale = shape.get("scale", "1 1 1")
            reduce_mesh = lightweight_visuals and kind == "visual"
            key = (path, scale, reduce_mesh)
            if key not in mesh_names:
                name = f"mesh_{len(mesh_names)}"
                filename = name + ".msh"
                mesh = load_mesh(path).copy()
                mesh.merge_vertices()
                if "balls" not in scene and path.name == "J8.dae":
                    # The CAD export has two detached triangles outside the
                    # mirrored J7 jaw envelope. Keep both real jaw components.
                    pieces = mesh.split(only_watertight=False)
                    outliers = [part for part in pieces if len(part.faces) == 1
                                and part.bounds[0, 0] > .04]
                    if len(outliers) == 2:
                        mesh = trimesh.util.concatenate([part for part in pieces
                                                         if part not in outliers])
                vertices, faces = mesh.vertices, mesh.faces
                if reduce_mesh:
                    vertices, faces = cluster_visual_mesh(vertices, faces, np.fromstring(scale, sep=" "))
                vertices = np.asarray(vertices, dtype="<f4")
                faces = np.asarray(faces, dtype="<i4")
                files[filename] = (np.array([len(vertices), 0, 0, len(faces)], dtype="<i4").tobytes()
                                   + vertices.tobytes() + faces.tobytes())
                ET.SubElement(assets, "mesh", name=name, file=filename, scale=scale)
                mesh_names[key] = name
            return {"type": "mesh", "mesh": mesh_names[key]}
        if shape.tag == "box":
            return {"type": "box", "size": numbers(np.fromstring(shape.get("size"), sep=" ") / 2)}
        if shape.tag == "cylinder":
            return {"type": "cylinder", "size": numbers([float(shape.get("radius")), float(shape.get("length")) / 2])}
        return {"type": "sphere", "size": shape.get("radius")}

    def add_link(parent, name):
        link = links[name]
        if name in joints:
            joint = joints[name]
            position, rotation = origin(joint)
            body = ET.SubElement(parent, "body", name=name, pos=numbers(position), quat=numbers(wxyz(rotation)))
            joint_name = joint.get("name")
            if spec.m1 and joint_name in FINGER_NAMES:
                # The training model locks the fingers. Piper-X uses symmetric
                # slides along the gripper's lateral axis with 50 mm per jaw.
                outward = np.array([-1., 0., 0.]) if joint_name == FINGER_NAMES[0] else np.array([1., 0., 0.])
                ET.SubElement(body, "joint", name=joint_name, type="slide",
                              axis=numbers(rotation.inv().apply(outward)), range=f"0 {FINGER_TRAVEL}")
            elif joint.get("type") != "fixed":
                limit = joint.find("limit")
                bounds = ({"limited": "false"} if joint_name in spec.wheel_joints else
                          {"range": limit.get("lower") + " " + limit.get("upper")})
                ET.SubElement(body, "joint", name=joint_name, axis=joint.find("axis").get("xyz"),
                              type="slide" if joint.get("type") == "prismatic" else "hinge", **bounds)
        else:
            body = ET.SubElement(parent, "body", name=name)
            ET.SubElement(body, "freejoint", name="root")
        inertial = link.find("inertial")
        if inertial is not None:
            pos, rotation = origin(inertial)
            inertia = inertial.find("inertia").attrib
            xx, yy, zz, xy, xz, yz = (float(inertia["i" + key]) for key in ("xx", "yy", "zz", "xy", "xz", "yz"))
            tensor = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
            principal, axes = np.linalg.eigh(tensor)
            if np.linalg.det(axes) < 0:
                axes[:, -1] *= -1
            ET.SubElement(body, "inertial", pos=numbers(pos),
                          quat=numbers(wxyz(rotation * Rotation.from_matrix(axes))),
                          mass=inertial.find("mass").get("value"),
                          diaginertia=numbers(np.maximum(principal, 1e-8)))
        for kind in ("visual", "collision"):
            # The audit measures exact tires and fingers. Other visual-only meshes
            # have no collision, inertial, FK or quality-check role.
            if audit_model and kind == "visual" and name not in audited_visuals:
                continue
            for index, node in enumerate(link.findall(kind)):
                pos, rotation = origin(node)
                color = node.find("./material/color")
                if kind == "visual":
                    rgba = color.get("rgba") if color is not None else ".65 .68 .72 1"
                    attrs = {"group": "1", "contype": "0", "conaffinity": "0", "rgba": rgba}
                else:
                    attrs = {"group": "3", "contype": "1", "conaffinity": "7", "rgba": ".9 .35 .15 .45"}
                ET.SubElement(body, "geom", name=f"{name}_{kind}_{index}",
                              pos=numbers(pos), quat=numbers(wxyz(rotation)), **geometry(node, kind), **attrs)
        for child in children[name]:
            add_link(body, child)

    add_link(world, spec.base_link)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), files)


class Robot:
    def __init__(self, scene, *, lightweight_visuals=False, render_quality="standard", model=None, audit_model=False):
        spec = self.spec = robot_description(scene.get("robot_id", "m1"))
        if scene.get("robot_configuration_version", spec.version) != spec.version and (
                spec.m1 or scene.get("robot_configuration_version") not in {"1", "2", "3"} or "urdf_sha256" not in scene):
            raise ValueError(f"Episode requires a different {spec.name} configuration version")
        if "urdf_sha256" in scene and scene["urdf_sha256"] != sha256(spec.urdf.read_bytes()).hexdigest():
            raise ValueError(f"Episode requires a different {spec.name} URDF")
        self.model = m = (build_model(scene, lightweight_visuals=lightweight_visuals, render_quality=render_quality,
                                         audit_model=audit_model)
                          if model is None else model)
        self.data = mj.MjData(m)
        self.base = m.body(spec.base_link).id
        self.tool = m.body(spec.tool_link).id
        self.fingers = [m.body(name).id for name in spec.finger_links]
        self.balls = [m.body(f"ball_{ball['id']}").mocapid[0] for ball in scene.get("balls", ())]
        self.objects = [m.body(f"entity_{obj['entity_id']}").mocapid[0]
                        for obj in scene.get("movable_objects", []) + scene.get("articulated_objects", [])]
        self.leg, self.wheel, self.arm, self.gripper = [
            np.array([m.joint(name).qposadr[0] for name in names])
            for names in (spec.leg_joints, spec.wheel_joints, spec.arm_joints, spec.finger_joints)
        ]
        self.wheel_bodies = np.array([m.body(link).id for link in spec.wheel_links])
        self.wheel_joints = np.array([m.joint(name).id for name in spec.wheel_joints])
        from .kinematics import stand_pose

        base = scene["robot_initial_pose"]
        self.set_pose(base, stand_pose(base[2], scene["floor_height"], spec), np.zeros(4),
                      spec.home_arm, [spec.finger_travel] * 2, [ball["position"] for ball in scene.get("balls", ())] if self.balls else None)

    def set_pose(self, base, leg, wheel, arm, fingers, balls=None, *, objects=None):
        d = self.data
        d.qpos[:7] = base
        d.qpos[self.leg] = leg
        d.qpos[self.wheel] = wheel
        d.qpos[self.arm] = arm
        d.qpos[self.gripper] = fingers
        if balls is not None:
            d.mocap_pos[self.balls] = balls
        if objects is not None:
            d.mocap_pos[self.objects] = objects[:, :3]
            d.mocap_quat[self.objects] = objects[:, 3:]
        mj.mj_kinematics(self.model, d)
        mj.mj_comPos(self.model, d)

    def report(self):
        m, spec = self.model, self.spec
        return {
            "urdf": str(spec.urdf.relative_to(ROOT)),
            "joint_qpos_addresses": {name: int(m.joint(name).qposadr[0])
                                     for name in (*spec.leg_joints, *spec.wheel_joints, *spec.arm_joints, *spec.finger_joints)},
            "visual_mesh_links": [m.body(int(m.geom_bodyid[i])).name for i in range(m.ngeom)
                                  if m.geom_group[i] == 1 and m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH],
            "collision_geometries": int(np.count_nonzero(m.geom_group == 3)),
            "finger_slide_travel_m": spec.finger_travel,
            "corrected_m1_visual_origins": visual_urdf_xml(spec.urdf)[1],
        }
