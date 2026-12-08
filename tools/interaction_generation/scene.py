"""Scene entities and rigid transforms. Lengths are metres and quaternions are wxyz."""

from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from tools.ball_collection.scene import numbers, wxyz


def pose(position, rotation=None):
    quat = [1., 0., 0., 0.] if rotation is None else wxyz(rotation)
    return np.r_[position, quat]


def rotation(value):
    return Rotation.from_quat(np.asarray(value)[..., [4, 5, 6, 3]])


def transform(parent, child):
    axes = rotation(parent)
    return np.concatenate([parent[..., :3] + axes.apply(child[..., :3]),
                           wxyz(axes * rotation(child))], axis=-1)


def inverse(value):
    axes = rotation(value).inv()
    return np.concatenate([axes.apply(-value[..., :3]), wxyz(axes)], axis=-1)


def interpolate(start, end, weight):
    axes = rotation(start)
    delta = (rotation(end) * axes.inv()).as_rotvec()
    weight = np.asarray(weight)[..., None]
    return np.concatenate([start[..., :3] + weight * (end[..., :3] - start[..., :3]),
                           wxyz(Rotation.from_rotvec(weight * delta) * axes)], axis=-1)


def half_extent(geometry, size, value, direction=(0., 0., 1.)):
    """Support function of a centred primitive in a world direction."""
    axis = rotation(value).inv().apply(direction)
    if geometry == "sphere":
        return np.full(axis.shape[:-1], size[0])
    if geometry == "box":
        return abs(axis) @ size
    if geometry == "capsule":
        return size[0] + size[1] * abs(axis[..., 2])
    return size[0] * np.linalg.norm(axis[..., :2], axis=-1) + size[1] * abs(axis[..., 2])


def supported_bottom(value, parts):
    """Lowest world Z over all transformed collision parts."""
    bottoms = []
    for part in parts:
        part_pose = transform(value, np.asarray(part["pose"]))
        bottoms.append(part_pose[..., 2] - half_extent(part["geometry"], part["size"], part_pose))
    return np.minimum.reduce(bottoms)


def joint_pose(entity, position):
    """Body FK for a prismatic or revolute joint with a local unit axis."""
    joint = entity["joint"]
    movement = np.asarray(position)[..., None] * np.asarray(joint["axis"])
    if joint["type"] == "prismatic":
        local = np.concatenate([movement, np.broadcast_to([1., 0., 0., 0.], (*movement.shape[:-1], 4))], axis=-1)
    elif joint["type"] == "revolute":
        local = np.concatenate([np.zeros_like(movement), wxyz(Rotation.from_rotvec(movement))], axis=-1)
    else:
        raise ValueError(f"Unsupported joint type {joint['type']}")
    return transform(np.asarray(entity["pose"]), local)


def moving_entities(scene):
    return scene["movable_objects"] + scene["articulated_objects"]


def add_visual_mesh(assets, body, name, part):
    """Small in-envelope meshes for the appearance layer."""
    style = part["visual_mesh"]
    if style == "carton":
        hx, hy, half_z = part["size"]
        corner = .12
        outline = np.array([[1, 1-corner], [1-corner, 1], [-1+corner, 1], [-1, 1-corner],
                            [-1, -1+corner], [-1+corner, -1], [1-corner, -1], [1, -1+corner]]) * [hx, hy]
        sections = [("box", [(-1, .93), (-.91, 1.), (.91, 1.), (1, .93)], ".77 .49 .24 1"),
                    ("label", [(-.43, 1.002), (.22, 1.002)], ".21 .41 .65 1")]
    else:
        radius, half_z = part["size"]
        angle = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        outline = radius * np.c_[np.cos(angle), np.sin(angle)]
        if style == "bottle":
            sections = [
                ("body", [(-1, .81), (-.92, .99), (-.80, 1.), (.28, .99), (.56, .60), (.82, .43)],
                 ".19 .57 .74 1"),
                ("label", [(-.65, 1.), (.02, 1.)], ".89 .94 .96 1"),
                ("cap", [(.79, .49), (.98, .49), (1, .44)], ".10 .25 .46 1"),
            ]
        else:
            sections = [("can", [(-1, .94), (-.93, 1.), (.93, 1.), (1, .94)], ".68 .73 .78 1"),
                        ("label", [(-.82, 1.003), (.82, 1.003)], ".20 .58 .35 1")]
    for suffix, profile, rgba in sections:
        vertices, faces = mesh_rings(outline, half_z, profile)
        mesh_name = f"{name}:{suffix}"
        ET.SubElement(assets, "mesh", name=mesh_name, vertex=numbers(vertices.ravel()), face=numbers(faces.ravel()))
        ET.SubElement(body, "geom", name=f"display:{mesh_name}", type="mesh", mesh=mesh_name,
                      pos=numbers(part["pose"][:3]), quat=numbers(part["pose"][3:]),
                      rgba=rgba, group="1", contype="0", conaffinity="0")


def mesh_rings(outline, half_z, profile):
    width = len(outline)
    vertices = np.concatenate([np.c_[radius * outline, np.full(width, height * half_z)]
                               for height, radius in profile])
    faces = []
    for ring in range(len(profile) - 1):
        for index in range(width):
            a, b = ring * width + index, ring * width + (index + 1) % width
            faces.extend([(a, b, b + width), (a, b + width, a + width)])
    end = len(vertices) - width
    for index in range(1, width - 1):
        faces.extend([(0, index + 1, index), (end, end + index, end + index + 1)])
    return vertices, np.asarray(faces)


def add_bottle_visual(assets, body, name, bottle):
    angle = 2 * np.pi * np.arange(48) / 48
    height = bottle["height"]

    def shell(label, profile, color):
        vertices = [[radius * np.cos(theta), radius * np.sin(theta), z - height / 2]
                    for z, radius in profile for theta in angle]
        count = len(angle)
        faces = []
        for ring in range(len(profile) - 1):
            for i in range(count):
                a = ring * count + i
                b = ring * count + (i + 1) % count
                faces.extend([(a, b, a + count), (b, b + count, a + count)])
        faces.extend((0, i + 1, i) for i in range(1, count - 1))
        last = (len(profile) - 1) * count
        faces.extend((last, last + i, last + i + 1) for i in range(1, count - 1))
        mesh = f"{name}_{label}"
        ET.SubElement(assets, "mesh", name=mesh, vertex=numbers(np.ravel(vertices)),
                      face=numbers(np.ravel(faces)))
        ET.SubElement(body, "geom", name=mesh, type="mesh", mesh=mesh,
                      rgba=numbers(color), group="1", contype="0", conaffinity="0")

    profile = bottle["profile"]
    shell("bottle", profile[:-2], bottle["body_rgba"])
    top, radius = profile[-1]
    shell("cap", [(.93 * height, radius), (top, radius)], bottle["cap_rgba"])
    radius = profile[0][1]
    shell("label", [(.22 * height, radius + .0003), (.47 * height, radius + .0003)],
          (.85, .79, .63, 1.))


def add_position_markers(world, assets, scene):
    options = scene.get("visualization", {})
    radius = options.get("marker_radius_m", .075)
    sources = scene["movable_objects"]
    goals = scene["task_goals"]
    markers = []
    if options.get("show_source_marker", True):
        markers.extend(("source_" + obj["entity_id"], obj["pose"][:2], obj["support_height"],
                        ".10 .43 1 .65", False) for obj in sources)
    if options.get("show_target_marker", True):
        markers.extend(("target_" + goal["entity_id"], goal["pose"][:2], goal["support_height"],
                        ".15 .85 .31 .70", True) for goal in goals)
    if options.get("show_robot_start_marker", False):
        markers.append(("robot", scene["robot_initial_pose"][:2], scene["floor_height"], ".8 .65 .28 .62", False))
    if not markers:
        return
    # Thin annulus on the support surface, with a gap around the bottle foot.
    count = 64
    angles = 2 * np.pi * np.arange(count) / count
    vertices = [(r * np.cos(t), r * np.sin(t), z)
                for z in (-.0005, .0005) for r in (radius - .011, radius) for t in angles]
    faces = []
    for i in range(count):
        j = (i + 1) % count
        for a, b in ((0, 1), (1, 3), (3, 2), (2, 0)):
            faces.extend(((a * count + i, b * count + i, b * count + j),
                          (a * count + i, b * count + j, a * count + j)))
    ET.SubElement(assets, "mesh", name="support_annulus", vertex=numbers(np.ravel(vertices)),
                  face=numbers(np.ravel(faces)))
    for name, xy, z, color, center in markers:
        attrs = dict(rgba=color, contype="0", conaffinity="0", group="4", mass="0")
        ET.SubElement(world, "geom", name=f"marker_{name}", type="mesh", mesh="support_annulus",
                      pos=numbers([*xy, z + .0019]), **attrs)
        if center:
            ET.SubElement(world, "geom", name=f"marker_{name}_center", type="cylinder",
                          size=".009 .0005", pos=numbers([*xy, z + .0019]), **attrs)


def add_entities(world, scene, assets):
    for entity in scene["static_entities"] + moving_entities(scene):
        name = f"entity_{entity['entity_id']}"
        dynamic = entity in moving_entities(scene)
        value = joint_pose(entity, entity["joint"]["initial"]) if "joint" in entity else entity["pose"]
        body = ET.SubElement(world, "body", name=name, pos=numbers(value[:3]), quat=numbers(value[3:]))
        if dynamic:
            body.set("mocap", "true")
        bottle = entity.get("bottle_visual")
        if bottle:
            add_bottle_visual(assets, body, name, bottle)
        for part in entity["parts"]:
            local = part["pose"]
            geom_name = f"{name}:{part['id']}"
            ET.SubElement(body, "geom", name=geom_name, type=part["geometry"],
                          pos=numbers(local[:3]), quat=numbers(local[3:]), size=numbers(part["size"]),
                          rgba=numbers(part["rgba"]), contype="4" if dynamic else "2",
                          conaffinity="7" if dynamic else "5", group="3" if bottle or "visual_mesh" in part else "0")
            if "visual_mesh" in part:
                add_visual_mesh(assets, body, geom_name, part)
    if scene.get("visualization", {}).get("style") == "presentation":
        if scene.get("robot_id") == "go2w_piper":
            add_position_markers(world, assets, scene)
        return
    for goal in scene["task_goals"]:
        if "pose" in goal:
            ET.SubElement(world, "geom", name=f"goal_{goal['entity_id']}", type="sphere",
                          size=".012", pos=numbers(goal["pose"][:3]), rgba=".15 .95 .48 .55",
                          contype="0", conaffinity="0")
