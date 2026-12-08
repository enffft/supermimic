"""Minimal Go2 scene with a finite support plane and physical button caps."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from supermimic.robots.spec import get_robot_spec

from .geometry import UP, ButtonGeometry, SurfaceGeometry

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs/push_elevator"
SPEC = get_robot_spec("go2")
LEGS = ("FL", "FR", "RL", "RR")
FREE, GROUND, WALL, PRESS = range(4)


def load_config(path=None):
    config = yaml.safe_load((CONFIGS / "default.yaml").read_text())
    config.update(yaml.safe_load((CONFIGS / "training.yaml").read_text()))
    if path is not None:
        for section, values in yaml.safe_load(Path(path).read_text()).items():
            config[section].update(values)
    return config


def robot_path(path=None):
    path = path or os.environ.get("GO2_ELEVATOR_ROBOT_XML")
    if not path or not Path(path).is_file():
        raise ValueError("Provide native Go2 MJCF via --robot-xml or GO2_ELEVATOR_ROBOT_XML")
    return Path(path).resolve()


def xyz(values):
    return " ".join(map(str, values))


def scene_geometry(c):
    span = c["surface_half_width"]
    surface = SurfaceGeometry(
        c["slope"], c["surface_friction"], ((0.0, c["surface_length"]), (-span, span))
    )
    button = ButtonGeometry(
        *(
            c[k]
            for k in (
                "button_diameter",
                "button_protrusion",
                "button_spacing",
                "travel",
                "trigger",
                "spring",
                "damping",
                "button_friction",
                "adjacent_button",
            )
        )
    )
    if not (
        0 < button.trigger < button.travel < button.protrusion
        and 0 < button.diameter < button.spacing
        and button.spring > 0
        and button.damping >= 0
        and button.friction > 0
    ):
        raise ValueError("Invalid mechanical button geometry or parameters")
    return surface, button


def build_xml(c, source, surface, button, visual, locomotion):
    root = ET.parse(source).getroot()
    root.set("model", "go2_loco_mani")
    compiler = root.find("compiler")
    compiler.set("meshdir", str(source.parent / compiler.get("meshdir", "")))
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib.update(timestep=str(c["timestep"]), integrator="implicitfast", cone="elliptic")
    actuator = root.find("actuator")
    if actuator is not None:
        root.remove(actuator)
    actuator = ET.SubElement(root, "actuator")
    for name, limit in zip(SPEC.joint_names, SPEC.effort_limits, strict=True):
        ET.SubElement(
            actuator,
            "motor",
            name=name + "_motor",
            joint=name,
            gear="1",
            ctrllimited="true",
            ctrlrange=xyz((-limit, limit)),
        )
    for keyframes in root.findall("keyframe"):
        root.remove(keyframes)
    world = root.find("worldbody")
    robot = world.find("body")
    collision_id = 0
    for body in robot.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("class") == "visual":
                if not visual:
                    body.remove(geom)
            else:
                geom.attrib.setdefault("name", f"{body.get('name')}_collision_{collision_id}")
                # Use the bit reserved for robot vs button contacts.
                geom.set("conaffinity", "3")
                collision_id += 1
    if not visual:
        assets = root.find("asset")
        for mesh in assets.findall("mesh"):
            assets.remove(mesh)
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="5 5 .05",
        rgba=".22 .25 .27 1",
        condim="3",
        priority="2",
        friction=f"{c['ground_friction']} .005 .001",
    )
    if locomotion:
        return ET.tostring(root, encoding="unicode"), robot.get("name")

    if visual:
        visual_cfg = root.find("visual")
        if visual_cfg is None:
            visual_cfg = ET.SubElement(root, "visual")
        if visual_cfg.find("global") is None:
            ET.SubElement(visual_cfg, "global", offwidth="1600", offheight="900")
        for light in world.findall("light"):
            world.remove(light)
        ET.SubElement(
            world,
            "light",
            pos="-1 -1.5 2.4",
            dir=".35 .3 -1",
            diffuse=".8 .8 .8",
            castshadow="true",
        )
        assets = root.find("asset")
        ET.SubElement(
            assets,
            "material",
            name="panel_metal",
            rgba=".45 .51 .54 1",
            shininess=".75",
            specular=".60",
        )
    (ulo, uhi), (vlo, vhi) = surface.valid_support_region
    frame = Rotation.from_matrix(surface.frame).as_quat(scalar_first=True)
    ET.SubElement(
        world,
        "geom",
        name="support_surface",
        type="box",
        pos=xyz(surface.surface_to_world((ulo + uhi) / 2.0, (vlo + vhi) / 2.0, -0.035)),
        size=xyz(((uhi - ulo) / 2.0, (vhi - vlo) / 2.0, 0.035)),
        quat=xyz(frame),
        rgba=".43 .46 .49 1",
        condim="3",
        priority="2",
        friction=f"{surface.friction} .005 .001",
    )
    u, v = c["button_surface_distance"], c["button_lateral"]
    offsets = (0.0, button.spacing) if button.adjacent else (0.0,)
    if not all(surface.contains(u - delta, v, button.radius) for delta in offsets):
        raise ValueError("Button face lies outside the finite support surface")
    if visual:
        ET.SubElement(
            world,
            "geom",
            name="panel",
            type="box",
            pos=xyz(surface.surface_to_world(u - offsets[-1] / 2, v, -0.001)),
            size=xyz((offsets[-1] / 2 + button.radius + 0.025, button.radius + 0.02, 0.0015)),
            quat=xyz(frame),
            material="panel_metal",
            contype="0",
            conaffinity="0",
        )
    for i, delta in enumerate(offsets):
        body = ET.SubElement(
            world,
            "body",
            name=f"button_{i}",
            pos=xyz(surface.surface_to_world(u - delta, v, button.protrusion)),
            quat=xyz(frame),
            gravcomp="1",
        )
        ET.SubElement(
            body,
            "joint",
            name=f"button_{i}",
            type="slide",
            axis="0 0 -1",
            range=xyz((0.0, button.travel)),
            limited="true",
            stiffness=str(button.spring),
            damping=str(button.damping),
            solreflimit=".004 1",
        )
        ET.SubElement(body, "inertial", pos="0 0 -.004", mass=".035", diaginertia="5e-6 5e-6 8e-6")
        ET.SubElement(
            body,
            "geom",
            name=f"cap_{i}",
            type="cylinder",
            pos="0 0 -.004",
            size=xyz((button.radius, 0.004)),
            rgba=".16 .29 .32 1",
            condim="3",
            priority="3",
            friction=f"{button.friction} .005 .001",
            contype="2",
            conaffinity="0",
        )
        if visual:
            sign = 1 - 2 * i
            for side in (-1, 1):
                ET.SubElement(
                    body,
                    "geom",
                    type="capsule",
                    fromto=xyz((sign * 0.007, 0.0, 0.00025, -sign * 0.001, side * 0.006, 0.00025)),
                    size=".0012",
                    rgba=".86 .93 .94 1",
                    contype="0",
                    conaffinity="0",
                )
    return ET.tostring(root, encoding="unicode"), robot.get("name")


@dataclass
class ContactSample:
    forces: np.ndarray
    active: np.ndarray
    button_forces: np.ndarray
    button_feet: np.ndarray
    button_points: np.ndarray
    unexpected_count: int
    peak_unexpected_penetration: float
    nonfoot_terrain_contact: bool
    unexpected_pairs: tuple[str, ...]


class Scene:
    def __init__(self, config, source, *, visual=False, locomotion=False):
        self.config = config
        self.source = source
        self.surface, self.button_geometry = scene_geometry(config["scene"])
        xml, root = build_xml(
            config["scene"], source, self.surface, self.button_geometry, visual, locomotion
        )
        self.model = m = mj.MjModel.from_xml_string(xml)
        self.data = mj.MjData(m)
        if tuple(m.joint(i).name for i in range(1, 13)) != SPEC.joint_names:
            raise ValueError("Expected floating-base Go2 in RobotSpec order")
        self.root = m.body(root).id
        self.foot = np.array([m.geom(leg + "_foot_collision").id for leg in LEGS])
        self.foot_index = {g: i for i, g in enumerate(self.foot)}
        if np.any(m.geom_type[self.foot] != mj.mjtGeom.mjGEOM_SPHERE):
            raise ValueError("Expected native spherical Go2 foot collisions")
        self.radius = m.geom_size[self.foot, 0].copy()
        self.floor = m.geom("floor").id
        self.wall = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "support_surface")
        count = 0 if locomotion else 1 + int(self.button_geometry.adjacent)
        self.button = np.array([m.geom(f"cap_{i}").id for i in range(count)], dtype=int)
        self.button_index = {g: i for i, g in enumerate(self.button)}
        self.button_qadr = np.array(
            [m.joint(f"button_{i}").qposadr[0] for i in range(count)], dtype=int
        )
        self.button_vadr = np.array(
            [m.joint(f"button_{i}").dofadr[0] for i in range(count)], dtype=int
        )
        self.button_mount_center = self.surface.surface_to_world(
            config["scene"]["button_surface_distance"], config["scene"]["button_lateral"]
        )
        self.button_center = np.asarray(
            [m.body(f"button_{i}").pos.copy() for i in range(count)]
        ).reshape(-1, 3)
        self.friction = np.array(
            [
                0.0,
                config["scene"]["ground_friction"],
                self.surface.friction,
                self.button_geometry.friction,
            ]
        )
        n = self.surface.normal_world
        self.normals = np.array([np.zeros(3), UP, n, n])
        self.limit = m.jnt_range[1:13].copy()
        self.gear = m.actuator_gear[:, 0].copy()
        if np.any(self.gear == 0.0) or not m.actuator_ctrllimited.all():
            raise ValueError("Expected finite, direct joint torque actuators")
        self.torque_bounds = np.sort(m.actuator_ctrlrange * self.gear[:, None], axis=1)
        self.torque_limits = np.min(np.abs(self.torque_bounds), axis=1)
        force_limited = m.actuator_forcelimited.astype(bool)
        self.torque_bounds[force_limited, 0] = np.maximum(
            self.torque_bounds[force_limited, 0],
            np.sort(m.actuator_forcerange[force_limited] * self.gear[force_limited, None])[:, 0],
        )
        self.torque_bounds[force_limited, 1] = np.minimum(
            self.torque_bounds[force_limited, 1],
            np.sort(m.actuator_forcerange[force_limited] * self.gear[force_limited, None])[:, 1],
        )
        self.torque_limits = np.min(np.abs(self.torque_bounds), axis=1)

    def set_state(self, qpos, press=0.0):
        self.data.qpos[:19] = qpos
        self.data.qpos[self.button_qadr] = 0.0
        if len(self.button):
            self.data.qpos[self.button_qadr[0]] = press
        self.data.qvel[:] = 0.0
        mj.mj_forward(self.model, self.data)

    def apply_torque(self, torque):
        bounds = self.torque_bounds
        self.data.ctrl[:] = np.clip(torque, bounds[:, 0], bounds[:, 1]) / self.gear

    def colors(self, triggered):
        for cap, active in zip(self.button, triggered, strict=True):
            self.model.geom_rgba[cap] = (0.10, 0.77, 0.32, 1) if active else (0.16, 0.29, 0.32, 1)

    def contact_kind(self, geom):
        return (
            GROUND
            if geom == self.floor
            else WALL
            if geom == self.wall
            else (PRESS if geom in self.button_index else FREE)
        )

    def unexpected(self, kinds):
        contacts = []
        for ct in self.data.contact:
            g1, g2 = map(int, ct.geom)
            if g2 in self.foot_index:
                g1, g2 = g2, g1
            i = self.foot_index.get(g1)
            kind = self.contact_kind(g2)
            if (
                i is not None
                and kind != FREE
                and kind == kinds[i]
                and (kind != PRESS or g2 == self.button[0])
            ):
                continue
            if ct.dist < 0.0:
                contacts.append(
                    (self.model.geom(g1).name, self.model.geom(g2).name, float(-ct.dist))
                )
        return contacts

    def sample_contacts(self, kinds=None):
        forces = np.zeros((4, 4, 3))
        active = np.zeros((4, 4), dtype=bool)
        button_force = np.zeros(len(self.button))
        button_feet = np.zeros((len(self.button), 4), dtype=bool)
        points = np.full((len(self.button), 4, 3), np.nan)
        max_force = np.zeros_like(button_feet, dtype=float)
        measurement = np.zeros(6)
        unexpected, penetration, nonfoot = [], 0.0, False
        for k, ct in enumerate(self.data.contact):
            g1, g2 = map(int, ct.geom)
            mj.mj_contactForce(self.model, self.data, k, measurement)
            if measurement[0] <= 1.0e-6:
                continue
            f = ct.frame.reshape(3, 3).T @ measurement[:3]
            if g1 in self.button_index or g2 in self.button_index:
                cap, other = (g1, g2) if g1 in self.button_index else (g2, g1)
                b = self.button_index[cap]
                button_force[b] += measurement[0]
                if other in self.foot_index:
                    i = self.foot_index[other]
                    button_feet[b, i] = True
                    if measurement[0] > max_force[b, i]:
                        max_force[b, i] = measurement[0]
                        points[b, i] = ct.pos
            if g2 in self.foot_index and g1 not in self.foot_index:
                g1, g2, f = g2, g1, -f
            i = self.foot_index.get(g1)
            kind = self.contact_kind(g2) if i is not None else FREE
            if kind != FREE:
                forces[i, kind] += -f
                active[i, kind] = True
            hit_terrain = any(self.contact_kind(g) != FREE for g in (g1, g2))
            nonfoot |= bool(hit_terrain and i is None)
            expected = kind != FREE and (kinds is None or kinds[i] == kind)
            expected &= kind != PRESS or g2 == self.button[0]
            if not expected:
                unexpected.append(f"{self.model.geom(g1).name} / {self.model.geom(g2).name}")
                penetration = max(penetration, -float(ct.dist))
        return ContactSample(
            forces,
            active,
            button_force,
            button_feet,
            points,
            len(unexpected),
            penetration,
            nonfoot,
            tuple(unexpected),
        )
