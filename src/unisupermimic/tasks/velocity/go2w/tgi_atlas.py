"""Compile the V1 atlas and query the same static collision surfaces."""

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
from xml.etree import ElementTree as ET

import torch

from unisupermimic.tasks.velocity.go2.heightfield import TerrainHeightField

SIZE = 8.0
FIRST_RISER = 1.4
SPAWN_X = 0.6
from .curriculum import DOMAINS


def box_name(row, domain, index):
    return f"tgi_step_{row}_{domain}_{index}"


def write_stairs(path, cfg):
    root = ET.Element("mujoco")
    world = ET.SubElement(root, "worldbody")
    for row, height in enumerate(cfg.step_heights):
        x0 = (row - len(cfg.step_heights) / 2) * SIZE
        for domain in range(4, 8):
            count = 4 if domain >= 6 else 1
            y = (domain - len(DOMAINS) / 2 + 0.5) * SIZE
            for index in range(count):
                riser = FIRST_RISER + index * cfg.tread
                lo, hi = (0, riser) if domain % 2 else (riser, SIZE)
                z = (count - index - 0.5 if domain % 2 else index + 0.5) * height
                ET.SubElement(
                    world,
                    "geom",
                    name=box_name(row, domain, index),
                    type="box",
                    pos=f"{x0 + (lo + hi) / 2} {y} {z}",
                    size=f"{(hi - lo) / 2} {SIZE / 2} {height / 2}",
                )
    ET.ElementTree(root).write(Path(path), encoding="unicode")


def materialize_grounded_scene(scene, cfg, directory):
    import mujoco
    from unisim.backend.mujoco.xml import materialize_hfield_attached_scene

    from .tgi_contacts import write_contact_sensors

    directory = Path(directory)
    stairs = directory / "stairs.xml"
    contacts = directory / "contacts.xml"
    write_stairs(stairs, cfg)
    write_contact_sensors(contacts)
    _, origins = materialize_hfield_attached_scene(
        model_file=scene.model_file,
        terrain_cfg=scene.terrain.generator,
        output_dir=directory,
        fragment_files=(*scene.fragment_files, str(stairs), str(contacts)),
        hfield_name=scene.terrain.hfield_name,
        geom_name=scene.terrain.geom_name,
    )

    # Warp's native box CCD rejects positive collision margins. Use the same
    # zero-margin single-contact CCD settings on both V1 backends.
    scene_file = directory / "scene.xml"
    tree = ET.parse(scene_file)
    option = tree.getroot().find("option")
    flag = option.find("flag")
    if flag is None:
        flag = ET.SubElement(option, "flag")
    flag.set("multiccd", "disable")
    for geom in tree.getroot().iter("geom"):
        if "margin" in geom.attrib:
            geom.set("margin", "0")
    tree.write(scene_file, encoding="unicode")
    return mujoco.MjModel.from_xml_path(str(scene_file)), origins


def flat_atlas_boundary(position):
    """Leave clearance for the full wheel footprint before the adjacent rough column."""
    x, y = position[..., :2].unbind(-1)
    return (x.abs() >= 23.55) | ((y + 28.0).abs() >= 3.55)


def last_riser_offset(domain, tread):
    return FIRST_RISER - SPAWN_X + (domain >= 6).float() * 3 * tread


def terrain_domain_boundary(position, domain, origin_xy):
    x, y = (position[..., :2] - origin_xy).unbind(-1)
    approach = domain >= 2
    left = torch.where(approach, -0.4, -3.55)
    right = torch.where(approach, 6.95, 3.55)
    return torch.where(
        domain == 0, flat_atlas_boundary(position),
        (x < left) | (x > right) | (y.abs() > 3.55),
    )


@dataclass(frozen=True)
class GroundedHeightField(TerrainHeightField):
    # Per atlas tile, up to four boxes stored as (lo_x, hi_x, top_z).
    boxes: torch.Tensor | None = None

    @classmethod
    def from_model(cls, field, model, levels):
        import mujoco

        tiles = torch.zeros(levels, 4, 4, 3)
        for row in range(levels):
            for domain in range(4, 8):
                for index in range(4 if domain >= 6 else 1):
                    geom_id = mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_GEOM, box_name(row, domain, index)
                    )
                    if (
                        geom_id < 0
                        or model.geom_bodyid[geom_id] != 0
                        or model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_BOX
                    ):
                        raise ValueError("Missing static V1 stair collision box")
                    x, y, z = model.geom_pos[geom_id]
                    sx, sy, sz = model.geom_size[geom_id]
                    if not abs(y - (domain - 3.5) * SIZE) < 1e-5 or sy != SIZE / 2:
                        raise ValueError("Compiled stair box is misaligned with atlas")
                    tiles[row, domain - 4, index] = torch.tensor([x - sx, x + sx, z + sz])
        digest = hashlib.sha256(field.fingerprint.encode() + tiles.numpy().tobytes()).hexdigest()
        return cls(
            field.heights,
            field.center,
            field.half_size,
            field.yaw,
            digest,
            field.constant,
            tiles.to(field.heights.device),
        )

    def to(self, device):
        return replace(self, heights=self.heights.to(device), boxes=self.boxes.to(device))

    def ground_height(self, world_xy):
        finite = torch.isfinite(world_xy).all(-1)
        clean = torch.where(finite[..., None], world_xy, 0.0)
        base = super().ground_height(clean)
        x, y = clean.unbind(-1)
        rows = self.boxes.shape[0]
        row = (x / SIZE + rows / 2).floor().long()
        column = (y / SIZE + 4).floor().long() - 4
        boxes = self.boxes[row.clamp(0, rows - 1), column.clamp(0, 3)]
        lo, hi, z = boxes.unbind(-1)
        inside = (x[..., None] >= lo) & (x[..., None] < hi)
        valid = (row >= 0) & (row < rows) & (column >= 0) & (column < 4)
        top = z.masked_fill(~inside, -torch.inf).amax(-1)
        height = torch.maximum(base, torch.where(valid, top, -torch.inf))
        return torch.where(finite, height, torch.nan)
