"""Closed elevator lobby. World +X goes into the wall, +Z is up."""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import yaml

from supermimic.robots.spec import get_robot_spec

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs/push_elevator"
SPEC = get_robot_spec("go2")
LEGS = ("FL", "FR", "RL", "RR")
BUTTONS = ("up", "down")
FREE, GROUND, WALL, PRESS = range(4)
NORMALS = np.array([[0., 0., 0.], [0., 0., 1.], [-1., 0., 0.], [-1., 0., 0.]])


def load_config(path):
    config = yaml.safe_load((CONFIGS / "default.yaml").read_text())
    path = Path(path)
    if not path.is_file():
        path = CONFIGS / path.with_suffix(".yaml")
    for section, values in yaml.safe_load(path.read_text()).items():
        for key, value in values.items():
            if isinstance(value, dict) and isinstance(config[section].get(key), dict):
                config[section][key].update(value)
            else:
                config[section][key] = value
    return config


def robot_path(path=None):
    path = path or os.environ.get("GO2_ELEVATOR_ROBOT_XML")
    if not path or not Path(path).is_file():
        raise ValueError("Provide a native Go2 MJCF via --robot-xml or GO2_ELEVATOR_ROBOT_XML")
    return Path(path).resolve()


def xyz(values):
    return " ".join(map(str, values))


def box(parent, name, pos, size, material=None, **attrs):
    if material:
        attrs.update(material=material, contype="0", conaffinity="0")
    return ET.SubElement(parent, "geom", name=name, type="box", pos=xyz(pos), size=xyz(size), **attrs)


def lobby_xml(config, source):
    c = config["scene"]
    if not (0 < c["trigger"] < c["travel"] < c["button_protrusion"]
            and c["button_diameter"] < c["button_spacing"]):
        raise ValueError("Button diameter, trigger, travel and protrusion are inconsistent")
    motion = config["motion"]
    if not c["trigger"] <= motion["press_depth"] <= c["travel"]:
        raise ValueError("The reference press depth must reach the threshold within the slide travel")
    root = ET.parse(source).getroot()
    root.set("model", "go2_elevator")
    compiler = root.find("compiler")
    compiler.set("meshdir", str(source.parent / compiler.get("meshdir", "")))
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("timestep", str(c["timestep"]))
    option.set("integrator", "implicitfast")
    option.set("cone", "elliptic")
    # Keep the robot's physical shapes and native joint limits. Use SuperMimic's
    # conservative effort limits in joint order for the direct-torque motors.
    actuator = root.find("actuator")
    if actuator is not None:
        root.remove(actuator)
    actuator = ET.SubElement(root, "actuator")
    for name, limit in zip(SPEC.joint_names, SPEC.effort_limits, strict=True):
        ET.SubElement(actuator, "motor", name=name + "_motor", joint=name,
                      gear="1", ctrllimited="true", ctrlrange=xyz((-limit, limit)))
    for keyframes in root.findall("keyframe"):
        root.remove(keyframes)

    assets = root.find("asset")
    materials = {
        "lobby_wall": (".62 .60 .55 1", ".12", ".02"),
        "door_left": (".42 .45 .47 1", ".65", ".45"),
        "door_right": (".49 .51 .52 1", ".60", ".38"),
        "frame": (".23 .25 .26 1", ".7", ".36"),
        "dark_trim": (".12 .13 .14 1", ".3", ".10"),
        "plate": (".36 .40 .43 1", ".75", ".48"),
        "button_cap": (".17 .20 .22 1", ".65", ".26"),
        "arrow": (".84 .90 .92 1", ".35", ".08"),
        "threshold": (".54 .52 .46 1", ".7", ".25"),
    }
    for name, (rgba, shiny, reflectance) in materials.items():
        ET.SubElement(assets, "material", name=name, rgba=rgba, shininess=shiny,
                      specular=reflectance)
    ET.SubElement(assets, "texture", name="tile", type="2d", builtin="checker",
                  width="256", height="256", rgb1=".33 .34 .34", rgb2=".35 .36 .36",
                  mark="edge", markrgb=".28 .29 .29")
    ET.SubElement(assets, "material", name="tiles", texture="tile", texrepeat="2 2",
                  texuniform="true", shininess=".22", specular=".17")
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    if visual.find("global") is None:
        ET.SubElement(visual, "global", offwidth="1280", offheight="720")
    if visual.find("quality") is None:
        ET.SubElement(visual, "quality", shadowsize="2048", offsamples="4")
    headlight = visual.find("headlight")
    if headlight is None:
        headlight = ET.SubElement(visual, "headlight")
    headlight.attrib.update(ambient=".39 .39 .38", diffuse=".42 .42 .41", specular=".12 .12 .12")

    world = root.find("worldbody")
    base = world.find("body")
    for index, geom in enumerate(base.iter("geom")):
        if geom.get("class") != "visual":
            geom.attrib.setdefault("name", f"go2_collision_{index}")
    for light in world.findall("light"):
        world.remove(light)
    for pos, direction, diffuse, shadow in [
        ("-1.45 -.9 2.1", ".35 .15 -1", ".90 .87 .82", "true"),
        ("-1 .95 2.35", ".45 -.4 -1", ".52 .55 .60", "false"),
        ("-.25 -1.5 1.9", ".1 .25 -1", ".24 .24 .24", "false"),
    ]:
        ET.SubElement(world, "light", pos=pos, dir=direction, diffuse=diffuse,
                      directional="false", cutoff="80", attenuation="1 0 .075",
                      castshadow=shadow, ambient=".13 .13 .13")
    for name, pos, axes, fovy in [
        ("third_person", "-2.14 -1.72 1.40", ".66 -.75 0 .11 .10 .989", "55"),
        ("side", "-.63 -2.10 .71", "1 0 0 0 .09 .996", "48"),
        ("front", "-1.85 0 .77", "0 -1 0 .16 0 .99", "45"),
        ("button", f"-.49 {c['button_y'] + .64} {c['button_height'] + .14}",
         "-.79 -.61 0 .11 -.14 .984", "28"),
    ]:
        ET.SubElement(world, "camera", name=name, pos=pos, xyaxes=axes, fovy=fovy)

    ET.SubElement(world, "geom", name="floor", type="plane", size="6 5 .05",
                  material="tiles", condim="3", priority="2",
                  friction=f"{c['ground_friction']} .005 .001")
    h, w = c["door_height"], c["door_width"]
    door_y = c["button_y"] - .18 - w / 2
    room = c["wall_height"] / 2
    box(world, "wall_collision", (.075, 0, room), (.075, 3., room),
        group="3", condim="3", priority="2", friction=f"{c['wall_friction']} .005 .001",
        rgba="0 0 0 0")
    for j, (lo, hi) in enumerate([(-3., door_y-w/2), (door_y+w/2, 3.)]):
        box(world, f"lobby_wall_{j}", (.07, (lo+hi)/2, room), (.07, (hi-lo)/2, room),
            "lobby_wall")
        box(world, f"skirting_{j}", (-.003, (lo+hi)/2, .043), (.003, (hi-lo)/2, .042),
            "dark_trim")
    for side in (-1, 1):
        box(world, f"return_wall_{side}", (-2.35, side*3.02, room), (2.35, .02, room),
            "lobby_wall")
        box(world, f"return_skirting_{side}", (-2.35, side*2.998, .043), (2.35, .005, .042),
            "dark_trim")
    box(world, "rear_wall_visual", (-4.70, 0, room), (.02, 3.02, room), "lobby_wall")
    box(world, "ceiling_visual", (-2.35, 0, c["wall_height"]+.025),
        (2.35, 3.02, .025), "lobby_wall")
    box(world, "header_wall", (.07, door_y, (c["wall_height"]+h)/2),
        (.07, w/2, (c["wall_height"]-h)/2), "lobby_wall")
    box(world, "door_back", (.035, door_y, h/2), (.026, w/2, h/2), "dark_trim")
    for j, sign in enumerate((-1, 1)):
        box(world, f"door_leaf_{j}", (.017, door_y+sign*w/4, h/2),
            (.012, w/4-.004, h/2-.008), ("door_left", "door_right")[j])
        box(world, f"door_jamb_{j}", (-.003, door_y+sign*w/2, h/2),
            (.012, .028, h/2+.022), "frame")
    box(world, "door_header", (-.003, door_y, h), (.012, w/2+.028, .026), "frame")
    box(world, "door_sill", (-.028, door_y, .001), (.055, w/2+.023, .001), "threshold")
    box(world, "indicator", (-.003, door_y, h+.125), (.008, .092, .033), "dark_trim")
    box(world, "indicator_segment", (-.012, door_y, h+.125), (.001, .016, .004), "arrow")

    rad = c["button_diameter"]/2
    depth, protrusion = c["panel_depth"], c["button_protrusion"]
    panel = (-depth/2, c["button_y"], c["button_height"]-c["button_spacing"]/2)
    size = (depth/2, rad+.022, c["button_spacing"]/2+rad+.024)
    box(world, "panel", panel, size, "plate")
    box(world, "panel_collision", panel, size, group="3", rgba="0 0 0 0",
        priority="2", condim="3", friction=f"{c['wall_friction']} .005 .001")
    front = -depth-protrusion
    for index, name in enumerate(BUTTONS):
        z = c["button_height"] - index*c["button_spacing"]
        body = ET.SubElement(world, "body", name="button_" + name, pos=xyz((front, c["button_y"], z)))
        ET.SubElement(body, "joint", name="button_" + name, type="slide", axis="1 0 0",
                      range=xyz((0, c["travel"])), limited="true", stiffness=str(c["spring"]),
                      damping=str(c["damping"]), solreflimit=".004 1")
        ET.SubElement(body, "inertial", pos=".004 0 0", mass=".035", diaginertia="8e-6 5e-6 5e-6")
        cylinder = {"type": "cylinder", "quat": ".70710678 0 .70710678 0"}
        ET.SubElement(body, "geom", name=name+"_contact", pos=".004 0 0", size=xyz((rad, .004)),
                      group="3", rgba="0 0 0 0", condim="3", priority="3",
                      friction=f"{c['button_friction']} .005 .001",
                      contype="2", conaffinity="1", **cylinder)
        # Arrow in relief consists of a stem and chevron, with world Z up.
        ET.SubElement(body, "geom", name=name+"_cap", material="button_cap", pos=".0038 0 0",
                      size=xyz((rad, .0038)), contype="0", conaffinity="0", **cylinder)
        sign = 1 - 2*index
        box(body, name+"_stem", (-.00028, 0, -sign*rad*.13),
            (.00025, rad*.073, rad*.34), "arrow")
        for side in (-1, 1):
            ET.SubElement(body, "geom", type="capsule", name=f"{name}_arrow_{side}",
                          fromto=xyz((-.00036, 0, sign*rad*.51, -.00036, side*rad*.42, sign*rad*.09)),
                          size=str(rad*.073), material="arrow", contype="0", conaffinity="0")
    # Button faces and mount overlap at rest. Physically screen the mount and
    # both buttons against the robot while excluding their internal contacts.
    for geom in world.findall("geom"):
        geom.set("conaffinity", "1" if geom.get("name") in {"floor", "wall_collision", "panel_collision"}
                 else geom.get("conaffinity", "0"))
    for geom in base.iter("geom"):
        if geom.get("class") != "visual":
            geom.set("conaffinity", "3")
    for name in BUTTONS:
        world.find(f"body[@name='button_{name}']/geom[@name='{name}_contact']").set("conaffinity", "0")
    return ET.tostring(root, encoding="unicode"), base.get("name")


class Scene:
    def __init__(self, config, source):
        self.config = config
        self.source = source
        xml, root = lobby_xml(config, source)
        self.model = m = mj.MjModel.from_xml_string(xml)
        self.data = mj.MjData(m)
        names = tuple(m.joint(i).name for i in range(1, 13))
        if names != SPEC.joint_names or m.nq != 21 or m.nv != 20:
            raise ValueError("Expected a floating-base native 12-DoF Go2 and two slide joints")
        self.root = m.body(root).id
        self.foot = np.array([m.geom(leg + "_foot_collision").id for leg in LEGS])
        if (m.geom_type[self.foot] != mj.mjtGeom.mjGEOM_SPHERE).any():
            raise ValueError("Expected native spherical Go2 foot collisions")
        self.radius = m.geom_size[self.foot, 0].copy()
        self.floor = m.geom("floor").id
        self.wall = m.geom("wall_collision").id
        self.panel = m.geom("panel_collision").id
        self.button = np.array([m.geom(k+"_contact").id for k in BUTTONS])
        self.caps = np.array([m.geom(k+"_cap").id for k in BUTTONS])
        self.travel = config["scene"]["travel"]
        self.trigger = config["scene"]["trigger"]
        self.friction = np.array([0., *(config["scene"][k+"_friction"] for k in ("ground", "wall", "button"))])
        self.button_center = np.array([
            m.body("button_"+name).pos.copy() for name in BUTTONS
        ])
        self.limit = m.jnt_range[1:13].copy()

    def set_state(self, qpos, qvel=None, press=0.):
        d = self.data
        d.qpos[:19] = qpos
        d.qpos[19:] = (press, 0)
        d.qvel[:] = 0.
        if qvel is not None:
            d.qvel[:18] = qvel
        mj.mj_forward(self.model, d)

    def colors(self, triggered):
        for cap, active in zip(self.caps, triggered, strict=True):
            self.model.geom_matid[cap] = -1
            self.model.geom_rgba[cap] = (.10, .77, .32, 1) if active else (.17, .20, .22, 1)

    def unexpected(self, kinds):
        contacts = []
        for ct in self.data.contact:
            g1, g2 = ct.geom
            if g2 in self.foot:
                g1, g2 = g2, g1
            matches = np.flatnonzero(self.foot == g1)
            if len(matches):
                kind = int(kinds[matches[0]])
                if ((kind == GROUND and g2 == self.floor) or (kind == WALL and g2 == self.wall)
                        or (kind == PRESS and g2 == self.button[0])):
                    continue
            if ct.dist < 0.:
                contacts.append((self.model.geom(g1).name, self.model.geom(g2).name, float(-ct.dist)))
        return contacts
