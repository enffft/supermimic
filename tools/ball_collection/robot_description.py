"""Robot geometry and exported joint order for the shared reference generator."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import yaml

from tools.motion_generation.m1_kinematics import DEFAULT_URDF_PATH

ROOT = DEFAULT_URDF_PATH.parents[3]


@dataclass(frozen=True)
class RobotDescription:
    name: str
    urdf: Path
    base_link: str
    leg_joints: tuple
    wheel_joints: tuple
    arm_joints: tuple
    finger_joints: tuple
    wheel_links: tuple
    arm_links: tuple
    finger_links: tuple
    tool_link: str
    home_leg: tuple
    home_arm: tuple
    finger_travel: float
    m1: bool = False
    version: str = "1"
    carry_arm: tuple = ()
    pad_points: tuple = ()
    control_tcp: tuple = ()
    assembly_pairs: tuple = ()


@lru_cache(maxsize=None)
def robot_description(name="m1"):
    if name == "m1":
        from .scene import (ARM_NAMES, FINGER_LINKS, FINGER_NAMES, FINGER_TRAVEL,
                            HOME_ARM, HOME_LEG, LEG_NAMES, LEGS, TOOL, WHEEL_NAMES)

        return RobotDescription(name, DEFAULT_URDF_PATH, "BASE_LINK", LEG_NAMES, WHEEL_NAMES,
                                ARM_NAMES, FINGER_NAMES, tuple(f"{leg}_FOOT_LINK" for leg in LEGS),
                                ("piper_x_base_link", *(f"piper_x_link{i}" for i in range(1, 7))),
                                FINGER_LINKS, TOOL, tuple(HOME_LEG), tuple(HOME_ARM), FINGER_TRAVEL, m1=True)
    if name != "go2w_piper":
        raise ValueError(f"Unknown reference robot {name!r}")
    values = yaml.safe_load((ROOT / "configs/robots/go2w_piper.yaml").read_text())
    urdf = ROOT / values["urdf"]
    mount = ET.parse(urdf).find("./joint[@name='piper_mount']/origin")
    for key in ("xyz", "rpy"):
        if list(map(float, mount.get(key).split())) != values["arm_mount"][key]:
            raise ValueError(f"Go2w Piper mount {key} differs between the robot YAML and URDF")
    return RobotDescription(name=name, urdf=urdf, version=values["version"],
                            **{key: tuple(value) if isinstance(value, list) else value
                               for key, value in values["kinematics"].items()})
