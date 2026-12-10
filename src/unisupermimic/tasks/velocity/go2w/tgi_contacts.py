"""Native MuJoCo contact sensors, read at the last solved physics substep."""

from xml.etree import ElementTree as ET

import torch

from unisupermimic.rl.algos.supermimic.geometry import matvec

from .contract import MODEL

LEGS = ("FL", "FR", "RL", "RR")
WHEELS = tuple(f"robot/{leg}_wheel_collision" for leg in LEGS)
BODY_GEOMS = tuple(
    geom.get("name")
    for geom in ET.parse(MODEL.with_name("terrain_robot.xml")).findall(
        ".//worldbody//geom[@class='collision']"
    )
)
CONTACT_NAMES = tuple(f"tgi_contact_{i}" for i in range(len(WHEELS) + len(BODY_GEOMS)))
REPLAY_FIELDS = {
    "wheel_contact": (4, torch.bool),
    "wheel_force": (12, torch.float32),
    "nonwheel_collision": (2, torch.bool),
    "contact_valid": ((), torch.bool),
    "contact_event": ((), torch.bool),
    "traversal_success": ((), torch.bool),
}


def write_contact_sensors(path):
    root = ET.Element("mujoco")
    sensors = ET.SubElement(root, "sensor")
    for i, (name, geom) in enumerate(zip(CONTACT_NAMES, WHEELS + BODY_GEOMS)):
        wheel = i < len(WHEELS)
        ET.SubElement(
            sensors,
            "contact",
            name=name,
            body1="world",
            geom2=geom,
            data="found force",
            reduce="netforce" if wheel else "maxforce",
        )
    ET.ElementTree(root).write(path, encoding="unicode")


def contact_labels(sensors, rotation, previous_contact, fresh, vertical_speed, cfg):
    valid = torch.isfinite(sensors).all((-1, -2))
    sensors = torch.where(valid[:, None, None], sensors, 0.0)
    wheel = sensors[:, :4]
    force_world = wheel[..., 1:]
    force = matvec(rotation.transpose(-1, -2).unsqueeze(-3), force_world)
    force_norm = force_world.norm(dim=-1)
    contact = (wheel[..., 0] > 0) & (force_norm >= cfg.contact_n)
    nonwheel = sensors[:, 4:]
    magnitude = torch.where(nonwheel[..., 0] > 0, nonwheel[..., 1:].norm(dim=-1), 0.0)
    peak = magnitude.amax(-1)
    severe = peak >= cfg.collision_severe_n
    light = (peak >= cfg.collision_light_n) & ~severe
    switched = (contact != previous_contact).any(-1) & ~fresh
    event = switched | (force_norm.amax(-1) > 100) | (vertical_speed.abs() > 0.35) | severe | light
    return {
        "wheel_contact": contact,
        "wheel_force": torch.asinh(force / cfg.force_scale_n).flatten(-2),
        "nonwheel_collision": torch.stack((light, severe), -1),
        "contact_valid": valid,
        "contact_event": event & valid,
    }
