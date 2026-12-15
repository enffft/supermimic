"""Shared MJCF and task-indexed static geometry for the UniLab task."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from ..configuration_bank import ConfigurationBank, TaskKey
from ..scene import LEGS, SPEC, scene_geometry, xyz

ASSET = Path(__file__).parent / "assets/flat.xml"
JOINTS = tuple("robot/" + name for name in SPEC.joint_names)
FEET = tuple(f"robot/{leg}_foot_collision" for leg in LEGS)
FREE_FLOOR_X = -50.0


def fixtures(config, key):
    settings = dict(
        config["scene"],
        slope=key.slope,
        button_surface_distance=key.distance,
        button_lateral=key.lateral,
    )
    surface, button = scene_geometry(settings)
    angle = Rotation.from_matrix(surface.frame).as_quat(scalar_first=True)
    wall = surface.surface_to_world(settings["surface_length"] / 2, 0, -0.035)
    caps = np.stack(
        [
            surface.surface_to_world(key.distance - offset, key.lateral, button.protrusion)
            for offset in ((0, button.spacing) if button.adjacent else (0,))
        ]
    )
    return settings, surface, button, angle, wall, caps


def build_model(
    config, path, key, *, dt, visual, impulse_sensors=False, audit_geoms=(), track_com=False
):
    root = ET.parse(ASSET).getroot()
    root.set("model", "Go2LocoMani")
    asset = root.find("asset")
    for mesh in asset.findall("mesh"):
        if visual:
            mesh.set("file", str(ASSET.parent / mesh.get("file")))
        else:
            asset.remove(mesh)
    root.find("option").set("timestep", str(dt))
    world = root.find("worldbody")
    robot = world.find("./body[@name='robot/base']")
    for body in robot.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("type") == "mesh":
                if not visual:
                    body.remove(geom)
            elif config["scene"].get("disable_radar_proxy", False) and (
                body.get("name") == "robot/radar" or geom.get("name") == "robot/Head_lower_collision"
            ):
                geom.set("contype", "0")
                geom.set("conaffinity", "0")
            elif key is not None:
                geom.set("conaffinity", "3")
    sensor = root.find("sensor")
    if track_com:
        ET.SubElement(sensor, "subtreecom", name="robot_com", body="robot/base")
    terrains = ["terrain"]
    if key is not None:
        settings, surface, button, angle, wall, caps = fixtures(config, key)
        ET.SubElement(
            ET.SubElement(root, "custom"), "numeric", name="contact_sensor_maxmatch", data="128"
        )
        ET.SubElement(
            world,
            "geom",
            name="support_surface",
            type="box",
            pos=xyz(wall),
            size=xyz((settings["surface_length"] / 2, settings["surface_half_width"], 0.035)),
            quat=xyz(angle),
            rgba=".43 .46 .49 1",
            condim="3",
            priority="2",
            friction=f"{surface.friction} .005 .001",
        )
        terrains.append("support_surface")
        requested = settings.get("front_foot_ramp_friction")
        if requested is not None:
            if not math.isfinite(requested) or requested <= 0:
                raise ValueError("Front foot/ramp friction must be positive and finite")
            friction = max(requested, surface.friction)
            if friction > surface.friction:
                pairs = ET.SubElement(root, "contact")
                for foot in FEET[:2]:
                    ET.SubElement(
                        pairs,
                        "pair",
                        geom1="support_surface",
                        geom2=foot,
                        condim="3",
                        friction=f"{friction} {friction} .005 .001 .001",
                    )
        if settings.get("support_surface_only", False):
            caps = caps[:0]
        for i, pos in enumerate(caps):
            body = ET.SubElement(
                world, "body", name=f"button_{i}", pos=xyz(pos), quat=xyz(angle), gravcomp="1"
            )
            ET.SubElement(
                body,
                "joint",
                name=f"button_{i}",
                type="slide",
                axis="0 0 -1",
                range=xyz((0, button.travel)),
                limited="true",
                stiffness=str(button.spring),
                damping=str(button.damping),
                solreflimit=".004 1",
            )
            ET.SubElement(
                body, "inertial", pos="0 0 -.004", mass=".035", diaginertia="5e-6 5e-6 8e-6"
            )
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
            terrains.append(f"cap_{i}")
        frame = root.find("./keyframe/key")
        frame.set("qpos", frame.get("qpos") + " 0" * len(caps))
        ET.SubElement(
            sensor,
            "contact",
            name="self_contact",
            subtree1="robot/base",
            subtree2="robot/base",
            data="found",
            reduce="netforce",
        )
    for i, geom in enumerate(terrains):
        if key is not None:
            ET.SubElement(
                sensor,
                "contact",
                name=f"all_{i}",
                geom1=geom,
                subtree2="robot/base",
                data="found",
                reduce="netforce",
            )
        for leg, foot in enumerate(FEET):
            ET.SubElement(
                sensor,
                "contact",
                name=f"pair_{i}_{leg}",
                geom1=geom,
                geom2=foot,
                data="found force",
                reduce="netforce",
            )
        for j, body_geom in enumerate(audit_geoms):
            ET.SubElement(
                sensor, "contact", name=f"audit_{i}_{j}", geom1=geom,
                geom2=body_geom, data="found", reduce="netforce",
            )
    if impulse_sensors:
        from ..contact import PROXY_GEOMS

        for i, terrain in enumerate(terrains):
            for body, geom in enumerate(PROXY_GEOMS[4:], 4):
                ET.SubElement(
                    sensor,
                    "contact",
                    name=f"proxy_{i}_{body}",
                    geom1=terrain,
                    geom2=geom,
                    data="found force",
                    reduce="netforce",
                )
    path.write_text(ET.tostring(root, encoding="unicode"))
    return mj.MjModel.from_xml_path(str(path)), terrains


def verify_warp_contact_pairs(backend, model):
    """Confirm the compiled pair parameters reached the Warp model at startup."""
    warp_model = backend._device_model
    if not (
        np.array_equal(warp_model.pair_geom1.numpy(), model.pair_geom1)
        and np.array_equal(warp_model.pair_geom2.numpy(), model.pair_geom2)
        and np.allclose(warp_model.pair_friction.numpy(), model.pair_friction[None])
    ):
        raise RuntimeError("Compiled foot/ramp contact pairs differ on the Warp backend")


class TrainingBank:
    def __init__(
        self, path, config, device, fixed_key=None, *, button_curriculum=None, nominal_only=False
    ):
        bank = ConfigurationBank.load(path)
        if not bank.brace_only:
            raise ValueError("Training requires the double-front brace configuration bank")
        curriculum = config["curriculum"]
        slopes = [fixed_key.slope] if fixed_key is not None else curriculum["slopes"]
        distances = (
            [curriculum["nominal_surface_distance"]]
            if nominal_only
            else curriculum["button_surface_distances"]
        )
        lateral_offsets = [0.0] if nominal_only else curriculum["lateral_offsets"]
        keys_by_slope = [
            [fixed_key]
            if fixed_key
            else [
                TaskKey(slope, distance, lateral, leg)
                for distance in distances
                for lateral in lateral_offsets
                for leg in ("FL",)
            ]
            for slope in slopes
        ]
        keys = [key for row in keys_by_slope for key in row]
        self.keys = tuple(keys)
        candidates = [bank.query(key) for key in keys]
        if any(candidate is None for candidate in candidates):
            missing = [
                key for key, candidate in zip(keys, candidates, strict=True) if candidate is None
            ]
            raise ValueError(f"Missing exact brace configuration for {missing}")
        self.width = len(keys_by_slope[0])
        self.fixed_key = fixed_key
        self.button_index = self.button_count = None
        if button_curriculum is not None and fixed_key is None:
            cfg, nominal = button_curriculum, curriculum["nominal_surface_distance"]
            pools = []
            for level, group in enumerate(keys_by_slope):
                pool = []
                for index, key in enumerate(group):
                    delta = abs(key.distance - nominal)
                    if key.slope <= cfg["button_nominal_through_slope"]:
                        eligible = delta < 1e-8 and abs(key.lateral) < 1e-8
                    elif key.slope <= cfg["button_midrange_through_slope"]:
                        eligible = delta <= cfg["button_midrange_tolerance"] + 1e-8
                    else:
                        eligible = True
                    if eligible:
                        pool.append(level * self.width + index)
                if not pool:
                    raise ValueError(f"No button curriculum targets at slope {slopes[level]}")
                pools.append(pool)
            self.button_count = torch.tensor([len(row) for row in pools], device=device)
            padded = [row + [row[0]] * (self.width - len(row)) for row in pools]
            self.button_index = torch.tensor(padded, device=device)
        geometry = [fixtures(config, key)[2:] for key in keys]

        def tensor(array):
            return torch.as_tensor(np.asarray(array), dtype=torch.float32, device=device)

        self.qpos = tensor([p.qpos[0] for p in candidates])
        self.support = tensor([p.contact_points[0, :2] for p in candidates])
        self.quat = tensor([g[1] for g in geometry])
        self.wall_matrix = tensor(
            Rotation.from_quat(np.stack([g[1] for g in geometry]), scalar_first=True).as_matrix()
        )
        self.wall = tensor([g[2] for g in geometry])
        self.caps = tensor([g[3] for g in geometry])
        self.normals = tensor([fixtures(config, key)[1].normal_world for key in keys])
        self.legs = torch.tensor([LEGS.index(key.leg) for key in keys], device=device)
        self.lateral = tensor([key.lateral for key in keys])
        # Only stage-two validated initial poses enter brace reset. Those tests
        # used the native asset and PD+feedforward, so this is a warm-start
        # eligibility flag, never a success signal in the new environment.
        self.warm_start = torch.tensor([p.physics_hold_valid for p in candidates], device=device)

    def sample_indices(self, levels, unit):
        if self.button_index is None:
            return levels * self.width + (unit * self.width).long()
        return self.button_index[levels, (unit * self.button_count[levels]).long()]


class WarpFixtureRows:
    """Pinned UniSim 2.7.1 seam for MJWarp's per-world pose arrays.

    Buffers are expanded before any graph would be captured. The installed
    eager runtime permits replacement immediately after backend construction.
    Shape/identity and driver capability are checked before exposing writes.
    """

    def __init__(self, backend, model):
        from importlib.metadata import version

        import warp as wp

        if (version("unisim-core"), version("mujoco-warp")) != ("2.7.1", "3.11.0"):
            raise RuntimeError("Revalidate per-world fixture bindings on this UniSim/MJW version")
        if backend.get_tensor_runtime_diagnostics()["cuda_graph"].enabled:
            raise RuntimeError("Per-world fixture buffers must be installed before graph capture")
        self.bindings = {}
        for name in ("geom_pos", "geom_quat", "body_pos", "body_quat"):
            value = getattr(backend._device_model, name)
            n = backend.num_envs
            if value.shape[0] == 1 and n > 1:
                host = value.numpy()
                value = wp.array(np.repeat(host, n, axis=0), dtype=value.dtype, device=value.device)
                setattr(backend._device_model, name, value)
            if value.shape[0] != n:
                raise RuntimeError(f"Expected a writable {name} row for every world")
            self.bindings[name] = wp.to_torch(value)
        self.wall = model.geom("support_surface").id
        # MJWarp 3.11 kinematics skips world-welded geoms after make_data.
        # Update its world-space collision cache as well as the model rows.
        self.wall_xpos = wp.to_torch(backend._device_data.geom_xpos)
        self.wall_xmat = wp.to_torch(backend._device_data.geom_xmat)
        self.buttons = [model.body(f"button_{i}").id for i in range(model.nq - 19)]

    def write(self, rows, bank, indices, mani):
        poses = bank.caps[indices]
        wall = bank.wall[indices]
        # Park fixtures below the plane in Loco worlds. Caps have only a short
        # slide DOF and cannot travel into the locomotion area.
        park = wall.new_tensor((0.0, 0.0, -50.0))
        offset = (~mani)[:, None] * park
        wall_position = wall + offset
        self.bindings["geom_pos"][rows, self.wall] = wall_position
        self.wall_xpos[rows, self.wall] = wall_position
        self.wall_xmat[rows, self.wall] = bank.wall_matrix[indices]
        self.bindings["geom_quat"][rows, self.wall] = bank.quat[indices]
        for i, body in enumerate(self.buttons):
            self.bindings["body_pos"][rows, body] = poses[:, i] + offset
            self.bindings["body_quat"][rows, body] = bank.quat[indices]
