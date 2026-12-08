"""Small procedural scenes and task goals. Primitive sizes use MJCF half extents."""

import numpy as np
from scipy.spatial.transform import Rotation

from .scene import half_extent, joint_pose, pose, transform

from . import PICK_TASKS

WOOD = (.50, .32, .20, 1.)
METAL = (.36, .44, .55, 1.)
ORANGE = (.94, .47, .10, 1.)


def part(name, geometry, size, xyz=(0, 0, 0), axes=None, color=WOOD):
    return dict(id=name, geometry=geometry, size=list(size), pose=pose(xyz, axes).tolist(), rgba=list(color))


def entity(name, value, *parts, **fields):
    return dict(entity_id=name, pose=list(value), parts=list(parts), **fields)


def table(name, edge, y, height, yaw=0.):
    half_x, half_y = .22, .23
    top = part("top", "box", [half_x, half_y, .014], [0, 0, height - .014])
    legs = [part(f"leg_{i}", "box", [.018, .018, (height - .028) / 2], [x, yy, (height - .028) / 2])
            for i, (x, yy) in enumerate((x, yy) for x in (-.18, .18) for yy in (-.19, .19))]
    axes = Rotation.from_euler("z", yaw)
    center = [edge, y, 0] + axes.apply([half_x, 0, 0])
    return entity(name, pose(center, axes), top, *legs, support_surface=height)


def basket(edge, y):
    parts = [part("bottom", "box", [.23, .23, .009], [.23, 0, .009], color=METAL)]
    parts.extend(part(f"side_{i}", "box", size, [x, yy, size[2]], color=METAL)
                 for i, (x, yy, size) in enumerate([
                     (.004, 0, [.004, .23, .012]), (.453, 0, [.007, .23, .045]),
                     (.23, -.223, [.216, .007, .045]), (.23, .223, [.216, .007, .045])]))
    return entity("basket", pose([edge, y, 0]), *parts, support_surface=.018)


def supported(geometry, size, xy, height, axes):
    value = pose([*xy, height], axes)
    value[2] += half_extent(geometry, size, value)
    return value


def pick_scene(scene, task, rng, randomize):
    objects, goals, static = (scene[name] for name in ("movable_objects", "task_goals", "static_entities"))
    collecting = task == "object_collection"
    bottle = task == "bottle_reorientation"
    source_height = {"table_to_floor": .29, "table_transfer": .22, "bottle_reorientation": .21}.get(task, 0.)
    goal_height = {"floor_to_table": .24, "table_transfer": .34, "bottle_reorientation": .31}.get(task, 0.)
    specs = [("ball", "sphere", [.0275]), ("small_box", "box", [.027, .024, .038]),
             ("small_cylinder", "cylinder", [.025, .038])] if collecting else [
                 ("bottle", "cylinder", [.027, .048]) if bottle else ("block", "box", [.029, .025, .038])]
    field_order = rng.permutation(3) if collecting else ()
    field = np.asarray([[1.45, -.37], [1.03, -.014], [1.12, .30]])
    for i, (name, geometry, size) in enumerate(specs):
        source = np.array([1.04, 0.])
        target_center = np.array([2.26, 0.])
        source_table_yaw = 0.
        table_yaw = 0.
        if collecting:
            source = field[field_order[i]] + rng.uniform(-.035, .035, 2)
            target_center[0] += .076 * (2 - i)
        elif task == "table_transfer":
            target_center = np.array([1.64, .90])
            table_yaw = .32
        elif task == "table_to_floor":
            target_center = np.array([1.54, -.81])
            table_yaw = -.25
        if bottle:
            target_center = np.array([1.68, .75])
        if randomize:
            source += rng.uniform([-.055, -.055], [.055, .055])
            if source_height:
                source_table_yaw = rng.uniform(-.09, .09)
            if goal_height and not collecting:
                target_center += rng.uniform([-.14, -.11], [.14, .11])
                table_yaw += rng.uniform(-.12, .12)
            scale = rng.uniform(.96, 1.04)
            size = [s * scale for s in size]
            source_height += rng.uniform(-.015, .015) if source_height else 0.
            goal_height += rng.uniform(-.015, .015) if goal_height else 0.
        if collecting:
            goal_height = .018
        local_yaw = rng.uniform(-.075, .075) if randomize else 0.
        yaw = source_table_yaw + local_yaw
        place_yaw = local_yaw + table_yaw
        target = target_center.copy()
        if randomize:
            # Move the goal on its support while retaining the support's footprint.
            radius = [.008, .024] if collecting else [.010, .044] if bottle else [.028, .065]
            target += Rotation.from_euler("z", table_yaw).apply(
                np.r_[rng.uniform(-1., 1., 2) * radius, 0.])[:2]
        axes = Rotation.from_euler("z", yaw)
        initial_axes = axes * Rotation.from_euler("y", -np.pi / 2) if bottle else axes
        initial = supported(geometry, size, source, source_height, initial_axes)
        final = supported(geometry, size, target, goal_height, Rotation.from_euler("z", place_yaw))
        style = {"box": "carton", "cylinder": "bottle" if bottle else "tin"}.get(geometry)
        geometry_part = part("object", geometry, size, color=(.72, .87, .16, 1.) if geometry == "sphere" else ORANGE)
        if style is not None:
            geometry_part["visual_mesh"] = style
        objects.append(entity(name, initial, geometry_part,
                              mass=.065, friction=.6, support_height=source_height))
        goals.append(dict(entity_id=name, pose=final.tolist(), support_height=goal_height,
                          grasp_yaw=yaw, place_yaw=place_yaw, reorient=bottle))
        if source_height:
            edge = source - .09 * np.array([np.cos(source_table_yaw), np.sin(source_table_yaw)])
            static.append(table("source_table", *edge, source_height, yaw=source_table_yaw))
        if goal_height and not collecting:
            edge = target_center - (.040 if bottle else .09) * np.array([np.cos(table_yaw), np.sin(table_yaw)])
            static.append(table("target_table", *edge, goal_height, yaw=table_yaw))
    if collecting:
        static.append(basket(min(goal["pose"][0] for goal in goals) - .038, 0.))


def articulated(name, origin, parts, *, joint_type, axis, target, site, mode, site_part,
                tool_tilt=.0, cabinet=None):
    joint = dict(type=joint_type, axis=list(axis), initial=0., limits=sorted([0., target]), target=target)
    return entity(name, pose(origin), *parts, joint=joint, interaction_site=pose(site).tolist(),
                  mode=mode, site_part=site_part, tool_tilt=tool_tilt, cabinet=cabinet)


def contact_scene(scene, task, rng, randomize):
    static, moving, goals = (scene[name] for name in ("static_entities", "movable_objects", "task_goals"))
    shift = rng.uniform(-.035, .035) if randomize else 0.
    height_shift = rng.uniform(-.012, .012) if randomize else 0.
    if task == "object_push":
        x, z = 1.29 + shift, .078
        size = [.047, .057, z]
        block = part("object", "box", size, color=ORANGE)
        block["visual_mesh"] = "carton"
        moving.append(entity("push_block", pose([x, 0, z]), block,
                             mode="push", interaction_site=pose([-size[0], 0, .052]).tolist(),
                             site_part="object", mass=.14, support_height=0., friction=.55, tool_tilt=.72))
        goals.append(dict(entity_id="push_block", pose=pose([x + .22, 0, z]).tolist(), support_height=0.))
        return

    joints = scene["articulated_objects"]
    if task == "button_press":
        x = 1.19 + shift
        panel = part("face", "box", [.024, .48, .14], [x + .025, .32, .55 + height_shift], color=METAL)
        posts = [part(f"post_{i}", "box", [.035, .02, .22], [x + .07, y, .22], color=METAL)
                 for i, y in enumerate([-.12, .76])]
        static.append(entity("panel", pose([0, 0, 0]), panel, *posts))
        for i, (y, z) in enumerate([(0., .51), (.64, .57)]):
            name = f"button_{i}"
            z += height_shift
            cap = part("cap", "cylinder", [.038, .010], axes=Rotation.from_euler("y", np.pi / 2), color=ORANGE)
            joints.append(articulated(name, [x - .048, y, z], [cap], joint_type="prismatic",
                                      axis=[1, 0, 0], target=.015, site=[-.01, 0, 0],
                                      mode="press", site_part="cap", tool_tilt=.25))
    elif task == "drawer_open":
        x, z = 1.16 + shift, .48 + height_shift
        lower = z - .090
        cabinet = part("base", "box", [.23, .24, lower / 2], [x + .26, 0, lower / 2])
        surround = [part(f"side_{i}", "box", [.23, .024, .065], [x + .26, y, z])
                    for i, y in enumerate([-.215, .215])]
        cover = part("top", "box", [.23, .24, .02], [x + .26, 0, z + .098])
        back = part("back", "box", [.020, .24, .090], [x + .47, 0, z])
        static.append(entity("cabinet", pose([0, 0, 0]), cabinet, cover, back, *surround))
        face = part("front", "box", [.016, .175, .072], color=WOOD)
        handle = part("handle", "cylinder", [.019, .038], [-.105, 0, 0], color=METAL)
        mounts = [part(f"mount_{i}", "box", [.043, .009, .009], [-.06, 0, zz], color=METAL)
                  for i, zz in enumerate([-.026, .026])]
        bottom = part("bottom", "box", [.155, .163, .009], [.17, 0, -.060])
        tray = [part(f"tray_{i}", "box", [.155, .009, .041], [.17, y, -.010])
                for i, y in enumerate([-.159, .159])]
        joints.append(articulated("drawer", [x, 0, z], [face, handle, bottom, *tray, *mounts], joint_type="prismatic",
                                  axis=[-1, 0, 0], target=.23 + shift, site=[-.105, 0, 0],
                                  mode="pull", site_part="handle", tool_tilt=.62, cabinet="cabinet"))
    else:
        x, z = 1.16 + shift, .48 + height_shift
        hinge_y = -.29
        casing = part("housing", "box", [.20, .18, .22], [x + .235, -.10, z - .035])
        stand_height = z - .255
        stand = part("stand", "box", [.18, .15, stand_height / 2], [x + .245, -.10, stand_height / 2])
        static.append(entity("cabinet", pose([0, 0, 0]), casing, stand))
        leaf = part("leaf", "box", [.015, .185, .17], [0, .185, -.025])
        handle = part("handle", "cylinder", [.019, .039], [-.109, .29, 0], color=METAL)
        mounts = [part(f"mount_{i}", "box", [.048, .009, .009], [-.06, .29, zz], color=METAL)
                  for i, zz in enumerate([-.026, .026])]
        joints.append(articulated("door", [x, hinge_y, z], [leaf, handle, *mounts], joint_type="revolute",
                                  axis=[0, 0, 1], target=np.radians(90 + shift * 100), site=[-.109, .29, 0],
                                  mode="pull", site_part="handle", tool_tilt=.62, cabinet="cabinet"))
    for obj in joints:
        target = obj["joint"]["target"]
        site = transform(joint_pose(obj, target), np.asarray(obj["interaction_site"]))
        goals.append(dict(entity_id=obj["entity_id"], joint_position=target,
                          pose=site.tolist(), return_to_rest=obj["mode"] == "press"))


def instantiate(task, seed, randomize=False):
    rng = np.random.default_rng(seed)
    scene = dict(task_type=task, seed=seed, floor_height=0., initial_yaw=0.,
                 robot_initial_pose=pose([0, 0, .43]).tolist(), static_entities=[],
                 movable_objects=[], articulated_objects=[], task_goals=[])
    if randomize:
        scene["initial_yaw"] = rng.uniform(-.055, .055)
        scene["robot_initial_pose"] = pose([rng.uniform(-.08, .03), 0, .43],
                                           Rotation.from_euler("z", scene["initial_yaw"])).tolist()
    if task in PICK_TASKS:
        pick_scene(scene, task, rng, randomize)
    else:
        contact_scene(scene, task, rng, randomize)
    return scene
