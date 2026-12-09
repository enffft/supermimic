"""Audit saved references with independent URDF FK and MuJoCo collision geometry."""

from collections import Counter
from time import perf_counter
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from tools.motion_generation.collision_pairs import (
    CALIBRATED_ALLOWED_OVERLAP_LINK_PAIRS, CALIBRATED_PARENT_OVERLAP_LINK_PAIRS,
)
from tools.motion_generation.m1_kinematics import URDFModel

from .contact_planner import DIAGONALS
from .grasp import finger_clearance
from .scene import UP
from .trajectories import angular_velocity, derivative, integrate


class CollisionAudit:
    def __init__(self, robot):
        self.robot = robot
        model = robot.model
        self.links = [model.body(int(i)).name for i in model.geom_bodyid]
        self.names = [model.geom(i).name for i in range(model.ngeom)]
        spec = robot.spec
        self.wheels = set(spec.wheel_links)
        self.fingers = set(spec.finger_links)
        pairs = (CALIBRATED_ALLOWED_OVERLAP_LINK_PAIRS | CALIBRATED_PARENT_OVERLAP_LINK_PAIRS
                 if spec.m1 else spec.assembly_pairs)
        self.assembly_pairs = {frozenset(pair) for pair in pairs}
        # Mating adjacent arm housings have overlapping convex hulls.
        housings = spec.arm_links
        self.assembly_pairs.update(frozenset(pair) for pair in zip(housings, housings[1:]))
        self.assembly_pairs.discard(frozenset(self.fingers))

    def contacts(self, active_ball, jaw_contact, support_wheels=None, *, allowed=None):
        mj.mj_collision(self.robot.model, self.robot.data)
        failures = {}
        support_wheels = self.wheels if support_wheels is None else support_wheels
        for c in self.robot.data.contact:
            if c.dist >= -.0007:
                continue
            a, b = int(c.geom1), int(c.geom2)
            link_a, link_b = self.links[a], self.links[b]
            name_a, name_b = self.names[a], self.names[b]
            pair = frozenset((link_a, link_b))
            if len(pair) == 1 or pair in self.assembly_pairs:
                continue
            if ((name_a == "floor" and link_b in support_wheels)
                    or (name_b == "floor" and link_a in support_wheels)):
                continue
            if jaw_contact and f"ball_{active_ball}" in pair and pair.intersection(self.fingers):
                # Never allow deep interpenetration even on the designated pads.
                if c.dist >= -.0015:
                    continue
            if allowed is not None and allowed(link_a, name_a, link_b, name_b, c):
                continue
            key = "/".join(sorted((name_a, name_b)))
            failures[key] = min(failures.get(key, 0.), float(c.dist))
        return sorted(failures.items())


def event_groups(events):
    groups = {}
    for event in events:
        groups.setdefault(event["ball_id"], {})[event["name"]] = event["frame"]
    return groups


def drop_audit(clip, scene, groups):
    """Independently check the saved ballistic arc, rim opening and occupied slots."""
    errors = []
    landings = []
    basket = np.asarray(scene["basket_pose"][:3])
    half = np.asarray(scene["basket_inner_size"]) / 2
    gravity = 9.81
    releases = sorted((marks["release"], ball) for ball, marks in groups.items() if "release" in marks)
    for frame, ball in releases:
        position = clip["ball_reference_positions"][frame, ball]
        velocity = clip.get("grasp_center_velocity_world", clip["ee_velocity_world"])[frame, :3]
        radius = scene["balls"][ball]["radius"]
        floor = basket[2] + scene["basket_thickness"] + radius
        rim = basket[2] + scene["basket_height"] + radius
        if position[2] < rim:
            errors.append(f"ball_{ball}_release_below_rim")
            continue
        speed_z = velocity[2]
        duration = (speed_z + np.sqrt(speed_z**2 + 2 * gravity * (position[2] - floor))) / gravity
        rim_time = (speed_z + np.sqrt(speed_z**2 + 2 * gravity * (position[2] - rim))) / gravity
        horizontal = position[:2] + np.array([rim_time, duration])[:, None] * velocity[:2]
        if np.any(abs(horizontal - basket[:2]) + radius >= half):
            errors.append(f"ball_{ball}_rim_clearance")
        elapsed = np.minimum(clip["time"][frame:] - clip["time"][frame], duration)
        expected = position + elapsed[:, None] * velocity
        expected[:, 2] -= .5 * gravity * elapsed**2
        actual = clip["ball_reference_positions"][frame:, ball]
        if np.max(np.linalg.norm(expected - actual, axis=1)) > 1e-5:
            errors.append(f"ball_{ball}_ballistic_trace")
        # Extremize the squared distance to previously deposited spheres
        # over the continuous flight, including between 50 Hz samples.
        acceleration = np.array([0., 0., -.5 * gravity])
        for old, old_radius in landings:
            relative = position - old
            stationary = np.roots([2 * (acceleration @ acceleration), 3 * (acceleration @ velocity),
                                   velocity @ velocity + 2 * (acceleration @ relative), velocity @ relative])
            times = np.r_[0., duration, [r.real for r in stationary if abs(r.imag) < 1e-8 and 0 < r.real < duration]]
            separation = relative + times[:, None] * velocity + times[:, None]**2 * acceleration
            if np.linalg.norm(separation, axis=1).min() < radius + old_radius:
                errors.append(f"ball_{ball}_occupied_drop_path")
        landings.append((np.r_[horizontal[-1], floor], radius))
    return errors


def contacts_and_fk(robot, arm, clip, scene, events, dt, interaction=None, *, check_collisions=True):
    """Independent full-frame reloading plus half-frame checks in interaction windows."""
    checker = CollisionAudit(robot)
    spec = robot.spec
    floor = scene["floor_height"]
    model = robot.model
    groups = event_groups(events) if interaction is None else {}
    frame_count = len(clip["time"])
    finger_floor = np.empty(frame_count)
    arm_clearance = np.full((frame_count, 3), np.inf)
    link5_pitch = np.zeros(frame_count)
    centered_grasps = {}
    pick_frames = np.zeros(frame_count, dtype=bool)
    for marks in groups.values():
        if "grasp_start" in marks:
            first = marks.get("arm_deploy_start", marks.get("prepare", marks["pregrasp"]))
            last = marks.get("carry_ready", marks["lift_end"])
            pick_frames[first:last + 1] = True
    base_geoms = np.flatnonzero((model.geom_bodyid == robot.base) & (model.geom_group == 3))
    wrist_links = [model.body(link).id for link in spec.arm_links[-3:]]
    wrist_geoms = [np.flatnonzero((model.geom_bodyid == link) & (model.geom_group == 3))
                   for link in wrist_links]
    link5 = model.body(spec.arm_links[-2]).id
    wrist = model.body(spec.arm_links[-1]).id
    pairs = Counter()
    first = {}
    min_overlap = 0.
    leg_fk_error = 0.
    tcp_fk_error = 0.
    wheel_height_error = 0.
    wheel_geom_floor_error = 0.
    tread_clearances = []
    mask = clip["contact_mask"]
    expected_clearance = clip.get("wheel_clearance", np.zeros(mask.shape))
    actual_clearance = np.empty(mask.shape)
    cylinder_centers = np.empty((frame_count, 4, 3))
    actual_com = np.empty((frame_count, 3))
    mass = model.body_subtreemass[robot.base]
    ball_mass = scene.get("ball_mass", 0.)
    centers = np.empty((frame_count, 4, 3))
    axes = np.empty_like(centers)
    carrier = np.empty((frame_count, 4, 3, 3))
    carrier_bodies = model.body_parentid[robot.wheel_bodies]
    cylinders = [model.geom(f"{link}_collision_0").id for link in spec.wheel_links]
    tires = {}
    for link in spec.wheel_links:
        geom = model.geom(f"{link}_visual_0").id
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices = model.mesh_vert[start:start + count]
        tires[geom] = vertices[ConvexHull(vertices).vertices].astype(np.float64)
    mid_count = 0
    closure_ends = {marks["grasp_end"]: ball for ball, marks in groups.items() if "grasp_end" in marks}
    center_pose = clip.get("grasp_center_pose_actual_world", clip["ee_pose_actual_world"])
    tcp_offset = arm.tcp - arm.control_tcp
    urdf = URDFModel(spec.urdf, wheel_links=spec.wheel_links)
    mid_frames = set() if interaction is None else set(interaction.mid_frames)
    arm_approach_frames = np.flatnonzero(clip.get("arm_phase", clip["task_phase"]) == "ARM_APPROACH")
    mid_frames.update(arm_approach_frames - 1)
    for group in groups.values():
        if "grasp_end" in group:
            mid_frames.update(range(group["pregrasp"], group["lift_end"]))
        if "release" in group:
            mid_frames.update(range(max(0, group["release"] - round(.24 / dt)),
                                    min(frame_count - 1, group["release"] + round(.4 / dt))))
    rotating = np.r_[0, np.linalg.norm(np.diff(clip["arm_q"], axis=0), axis=1)]
    mid_frames.update(int(i) for i in np.flatnonzero(rotating > .065) if i < frame_count - 1)
    switches = np.flatnonzero(np.any(mask[1:] != mask[:-1], axis=1))
    for frame in switches:
        mid_frames.update(range(max(0, frame - 1), min(frame_count - 1, frame + 2)))
    fk_seconds = collision_seconds = 0.
    for i in range(frame_count):
        start = perf_counter()
        robot.set_pose(np.r_[clip["base_pos"][i], clip["base_quat"][i]],
                       clip["leg_q"][i], clip["wheel_q"][i], clip["arm_q"][i],
                       clip["gripper_q"][i],
                       clip["ball_reference_positions"][i] if interaction is None else None,
                       objects=None if interaction is None else interaction.poses(i))
        d = robot.data
        tcp, tool_axes = arm.pose(d)
        tcp_fk_error = max(tcp_fk_error, np.linalg.norm(tcp - center_pose[i, :3]),
                           np.linalg.norm(tcp - tool_axes @ tcp_offset - clip["ee_pose_actual_world"][i, :3]))
        leg_fk_error = max(leg_fk_error, np.max(np.linalg.norm(
            d.xpos[robot.wheel_bodies] - clip["wheel_center_target"][i], axis=1)))
        wheel_height_error = max(wheel_height_error, np.max(np.abs(
            d.xpos[robot.wheel_bodies, 2] - clip["wheel_center_fk"][i, :, 2])))
        centers[i] = d.xpos[robot.wheel_bodies]
        axes[i] = d.xaxis[robot.wheel_joints]
        carrier[i] = d.xmat[carrier_bodies].reshape(4, 3, 3)
        vertical = d.geom_xmat[cylinders, 8]
        rad, halfwidth = model.geom_size[cylinders, :2].T
        extent = np.sqrt(np.maximum(0, 1 - vertical**2)) * rad + np.abs(vertical) * halfwidth
        cylinder_centers[i] = d.geom_xpos[cylinders]
        actual_clearance[i] = cylinder_centers[i, :, 2] - extent - floor
        if mask[i].any():
            wheel_geom_floor_error = max(wheel_geom_floor_error, float(np.max(abs(actual_clearance[i, mask[i]]))))
        if interaction is None:
            attached_ids = clip["object_attached_reference"][i]
            payload = clip["ball_reference_positions"][i, attached_ids].sum(axis=0)
            actual_com[i] = (mass * d.subtree_com[robot.base] + ball_mass * payload) / (mass + ball_mass * attached_ids.sum())
        else:
            load = interaction.masses[i]
            actual_com[i] = (mass * d.subtree_com[robot.base] + load @ interaction.poses(i)[:, :3]) / (mass + load.sum())
            interaction.sample_wrist(i)
        if i % 17 == 0 or i in mid_frames or i == frame_count - 1:
            for geom, vertices in tires.items():
                z = vertices @ d.geom_xmat[geom].reshape(3, 3)[2] + d.geom_xpos[geom, 2]
                tread_clearances.append(float(z.min() - floor))
            position = clip["base_pos"][i]
            rotation = d.xmat[robot.base].reshape(3, 3)
            joints = dict(zip((*spec.leg_joints, *spec.arm_joints), np.r_[clip["leg_q"][i], clip["arm_q"][i]]))
            urdf_centers = [position + rotation @ urdf.link_position(link, joints)
                            for link in spec.wheel_links]
            leg_fk_error = max(leg_fk_error, np.max(np.linalg.norm(
                np.asarray(urdf_centers) - clip["wheel_center_fk"][i], axis=1)))
            tool_rotation, tool_position = urdf.link_transform(spec.tool_link, joints)
            urdf_tcp = position + rotation @ (tool_position + tool_rotation @ arm.tcp)
            tcp_fk_error = max(tcp_fk_error, np.linalg.norm(urdf_tcp - tcp))
        finger_floor[i] = finger_clearance(robot, floor)
        if pick_frames[i]:
            for index, link_geoms in enumerate(wrist_geoms):
                arm_clearance[i, index] = min(mj.mj_geomDistance(model, d, int(link_geom), int(base_geom), 1., None)
                                              for link_geom in link_geoms for base_geom in base_geoms)
            direction = d.xpos[wrist] - d.xpos[link5]
            link5_pitch[i] = np.degrees(np.arctan2(-direction[2], np.linalg.norm(direction[:2])))
        if i in closure_ends:
            ball = scene["balls"][closure_ends[i]]
            point = np.asarray(ball["position"])
            error = tool_axes.T @ (point - arm.measured_pad_center(d))
            local_ball = tool_axes.T @ (point - d.xpos[robot.tool])
            contact_points, distances = arm.jaw_contacts(clip["gripper_q"][i], local_ball)
            approach = tool_axes[:, 2]
            centered_grasps[ball["id"]] = {
                "grasp_approach_angle_deg": float(np.degrees(np.arctan2(-approach[2], np.linalg.norm(approach[:2])))),
                "ball_to_pad_center_error_m": float(np.linalg.norm(error)),
                "ball_to_pad_center_tool_x_m": float(error[0]),
                "ball_to_pad_center_tool_y_m": float(error[1]),
                "ball_to_pad_center_tool_z_m": float(error[2]),
                "ball_to_contact_pair_center_m": float(np.linalg.norm(local_ball - contact_points.mean(axis=0))),
                "left_ball_to_jaw_surface_gap_m": distances[0] - ball["radius"],
                "right_ball_to_jaw_surface_gap_m": distances[1] - ball["radius"],
            }
        fk_seconds += perf_counter() - start
        start = perf_counter()
        attached = np.flatnonzero(clip["object_attached_reference"][i])
        active = int(attached[0]) if len(attached) else int(clip["active_ball_id"][i])
        marks = groups.get(active, {})
        jaw_contact = ("grasp_start" in marks and marks["grasp_start"] <= i
                       <= marks.get("release", frame_count) + round(.2 / dt))
        for phase in (0, .5) if i in mid_frames else (0,):
            contact = mask[i] & mask[min(i + int(bool(phase)), frame_count - 1)]
            support_wheels = {link for link, down in zip(spec.wheel_links, contact) if down}
            if phase:
                mid_count += 1
                def mid(key):
                    return (clip[key][i] + clip[key][i + 1]) / 2
                quat = mid("base_quat")
                robot.set_pose(np.r_[mid("base_pos"), quat / np.linalg.norm(quat)], mid("leg_q"),
                               mid("wheel_q"), mid("arm_q"), mid("gripper_q"),
                               mid("ball_reference_positions") if interaction is None else None,
                               objects=None if interaction is None else interaction.poses(i, phase))
            allowed = None if interaction is None else interaction.allowed(i, phase)
            failures = checker.contacts(active, jaw_contact, support_wheels, allowed=allowed) if check_collisions else []
            if interaction is not None:
                failures += interaction.scene_contacts()
                interaction.sample_clearance()
            for pair, depth in failures:
                pairs[pair] += 1
                first.setdefault(pair, {"frame": i, "fraction": phase})
                min_overlap = min(min_overlap, depth)
        collision_seconds += perf_counter() - start
    omega = np.stack([angular_velocity(carrier[:, i], dt) for i in range(4)], axis=1)
    radial = -UP + axes[..., 2:3] * axes
    radial /= np.linalg.norm(radial, axis=-1, keepdims=True)
    # Reconstruct the support arm from the cylinder pose and its measured dimensions.
    # Near zero camber use the centre of the switching tread band.
    rim = -model.geom_size[cylinders, 1] * np.clip(axes[..., 2] / .0035, -1, 1)
    arm_vector = (cylinder_centers - centers + radial * model.geom_size[cylinders, 0, None]
                  + rim[..., None] * axes)
    velocity = (derivative(centers, dt) + np.cross(omega, arm_vector)
                + clip["wheel_qd"][..., None] * np.cross(axes, arm_vector))
    rolling_direction = np.cross(axes, UP)
    rolling_direction /= np.linalg.norm(rolling_direction, axis=-1, keepdims=True)
    rolling_error = np.sum(velocity * rolling_direction, axis=-1)
    lateral_error = np.sum(velocity * np.cross(UP, rolling_direction), axis=-1)
    # Independently build the physical hull directly from wheel FK.
    support = np.full(frame_count, -1.)
    fk_patch = (centers + arm_vector)[..., :2]
    counts = mask.sum(axis=1)
    for frame in range(frame_count):
        points = fk_patch[frame, mask[frame]]
        if counts[frame] == 2:
            start, end = points
            span = end - start
            length_sq = span @ span
            if length_sq > 1e-10:
                fraction = np.clip((actual_com[frame, :2] - start) @ span / length_sq, 0., 1.)
                support[frame] = -np.linalg.norm(actual_com[frame, :2] - (start + fraction * span))
            continue
        if counts[frame] < 3:
            continue
        try:
            hull = ConvexHull(points)
        except QhullError:
            continue
        support[frame] = np.min(-(hull.equations[:, :2] @ actual_com[frame, :2] + hull.equations[:, 2]))
    return {"collision_pairs": dict(pairs),
            "first_collision_frames": first, "deepest_penetration_m": min_overlap,
            "audited_frames": frame_count, "audited_midframes": mid_count,
            "finger_ground_clearance_m": float(finger_floor.min()),
            "independent_wheel_fk_max_m": float(leg_fk_error),
            "independent_tcp_fk_max_m": float(tcp_fk_error),
            "independent_rolling_residual_m_s": float(np.max(abs(rolling_error[mask]))) if mask.any() else 1.,
            "independent_lateral_slip_peak_m_s": float(np.max(abs(lateral_error[mask]))) if mask.any() else 1.,
            "independent_lateral_slip_rms_m_s": float(np.sqrt(np.mean(lateral_error[mask]**2))) if mask.any() else 1.,
            "independent_lateral_slip_integral_m": float(np.sum(abs(lateral_error[mask])) * dt),
            "independent_support_min_m": float(support.min()),
            "support_polygon_min_m": float(support[counts >= 3].min()) if np.any(counts >= 3) else None,
            "diagonal_com_distance_max_m": float(-support[counts == 2].min()) if np.any(counts == 2) else 0.,
            "diagonal_support_frames": int(np.count_nonzero(counts == 2)),
            "independent_support_margin_error_m": float(np.max(abs(support - clip["support_margin"]))),
            "max_swing_clearance_error_m": float(np.max(abs(actual_clearance[~mask] - expected_clearance[~mask])))
                if (~mask).any() else 0.,
            "wheel_ground_penetration_m": max(0., float(-actual_clearance.min())),
            "swing_peak_clearance_m": float(np.max(actual_clearance[~mask])) if (~mask).any() else 0.,
            "min_contact_count": int(mask.sum(axis=1).min()),
            "wheel_max_horizontal_frame_step_m": float(np.max(np.linalg.norm(np.diff(centers, axis=0)[..., :2], axis=-1))),
            "contact_clearance_consistent": bool(np.array_equal(mask, expected_clearance == 0)
                                                and np.all(actual_clearance[~mask] > -1e-5)),
            "wheel_angle_integration_error_rad": float(np.max(abs(clip["wheel_q"] - integrate(clip["wheel_qd"], dt)))),
            "wheel_height_replay_error_m": float(wheel_height_error),
            "max_collision_tire_floor_error_m": wheel_geom_floor_error,
            "sampled_visual_tire_floor_min_m": min(tread_clearances),
            "sampled_visual_tire_floor_max_m": max(tread_clearances),
            "collision_audit_s": collision_seconds, "independent_fk_s": fk_seconds}, finger_floor, arm_clearance, link5_pitch, centered_grasps


def audit(robot, arm, clip, scene, events, dt, *, expected_picks=None, expected_places=None,
          dynamic=False, interaction=None, check_collisions=True):
    geom, finger_floor, arm_clearance, link5_pitch, centered_grasps = contacts_and_fk(
        robot, arm, clip, scene, events, dt, interaction, check_collisions=check_collisions)
    spec = robot.spec
    xml = ET.parse(spec.urdf)
    joints = (*spec.leg_joints, *spec.wheel_joints, *spec.arm_joints)
    velocities = np.column_stack([clip[f"{part}_qd"] for part in ("leg", "wheel", "arm")])
    limits = np.array([float(xml.find(f"./joint[@name='{name}']/limit").get("velocity")) for name in joints])
    q = np.column_stack([clip[f"{part}_q"] for part in ("leg", "arm")])
    lo, hi = URDFModel(spec.urdf, wheel_links=spec.wheel_links).joint_limits((*spec.leg_joints, *spec.arm_joints))
    margin = np.minimum(q - lo, hi - q)
    actual_pose = clip.get("grasp_center_pose_actual_world", clip["ee_pose_actual_world"])
    reference_pose = clip.get("grasp_center_pose_reference_world", clip["ee_pose_reference_world"])
    tcp_error = np.linalg.norm(actual_pose[:, :3] - reference_pose[:, :3], axis=1)
    qa, qr = clip["ee_pose_actual_world"][:, 3:], clip["ee_pose_reference_world"][:, 3:]
    relative = Rotation.from_quat(qa[:, [1, 2, 3, 0]]) * Rotation.from_quat(qr[:, [1, 2, 3, 0]]).inv()
    orientation_error = relative.magnitude()
    wheel_depth = clip["contact_point"][..., 2] - scene["floor_height"]
    in_grasp = np.isin(clip["task_phase"], ["VELOCITY_MATCH", "DESCEND", "GRASP", "LIFT"])
    mask = clip["contact_mask"]
    stepping = bool((~mask).any())
    diagonal = clip.get("contact_gait", np.asarray("crawl")).item() == "diagonal"
    diagonal_valid = all(tuple(np.flatnonzero(row)) in DIAGONALS for row in mask[mask.sum(axis=1) == 2])
    locked = clip.get("contact_locked", np.zeros(len(mask), dtype=bool))
    polygon_margin = geom["support_polygon_min_m"]
    support_valid = polygon_margin is not None and polygon_margin > 0.
    if diagonal:
        support_valid &= (diagonal_valid and not np.any(mask.sum(axis=1) == 3)
                          and geom["min_contact_count"] >= 2
                          and geom["diagonal_com_distance_max_m"] <= .08)
    else:
        support_valid &= geom["min_contact_count"] >= 3
    stats = {
        **geom, "finite": all(np.isfinite(v).all() for v in clip.values() if v.dtype.kind in "fciu"),
        "quaternion_norm_error": float(np.max(abs(np.linalg.norm(clip["base_quat"], axis=1) - 1))),
        "quaternion_min_consecutive_dot": float(np.min(np.sum(clip["base_quat"][:-1] * clip["base_quat"][1:], axis=1))),
        "time_step_error_s": float(np.max(abs(np.diff(clip["time"]) - dt))),
        "min_joint_margin_rad": float(margin.min()),
        "joint_peak_speed_rad_s": dict(zip(joints, np.max(abs(velocities), axis=0).tolist())),
        "joint_peak_acceleration_rad_s2": dict(zip(joints, np.max(abs(derivative(velocities, dt)), axis=0).tolist())),
        "max_joint_speed_limit_ratio": float(np.max(abs(velocities) / limits)),
        "piper_position_error_m": float(tcp_error.max()),
        "piper_orientation_error_rad": float(orientation_error.max()),
        "min_support_margin_m": float(clip["support_margin"].min()),
        "wheel_contact_z_error_m": float(abs(wheel_depth).max()),
        "max_rolling_residual_m_s": float(abs(clip["rolling_residual"]).max()),
        "max_lateral_slip_m_s": float(abs(clip["lateral_slip_residual"]).max()),
        "max_interaction_lateral_slip_m_s": float(abs(clip["lateral_slip_residual"][in_grasp]).max())
            if in_grasp.any() else 0.,
        "peak_gripper_speed_m_s": float(np.max(abs(clip["gripper_qd"]))),
        "peak_gripper_acceleration_m_s2": float(np.max(abs(derivative(clip["gripper_qd"], dt)))),
        "contact_transitions": int(np.count_nonzero(np.diff(clip["contact_mask"], axis=0))),
        "max_yaw_step_rad": float(np.max(abs(np.diff(clip["base_rpy"][:, 2])))),
        "peak_frame_step": {name: float(np.max(abs(np.diff(clip[name], axis=0)))) for name in
                            ("base_pos", "base_lin_vel", "base_ang_vel", "leg_q", "arm_q", "wheel_q", "gripper_q")},
        "physical_grasp_validated": False,
    }
    passes = (stats["finite"] and not stats["collision_pairs"] and support_valid and mask[locked].all()
              and stats["min_joint_margin_rad"] >= 0 and stats["max_joint_speed_limit_ratio"] <= 1
              and stats["piper_position_error_m"] < 2e-5 and stats["finger_ground_clearance_m"] >= 0
              and stats["independent_wheel_fk_max_m"] < 1e-5 and stats["time_step_error_s"] < 1e-8
              and stats["max_collision_tire_floor_error_m"] < 1e-5
              and stats["independent_rolling_residual_m_s"] < .002
              and stats["independent_support_margin_error_m"] < 1e-5
              and stats["wheel_ground_penetration_m"] < 1e-5
              and stats["max_swing_clearance_error_m"] < 1e-5 and stats["contact_clearance_consistent"]
              and stats["wheel_max_horizontal_frame_step_m"] < .04
              and (not stepping or (stats["independent_lateral_slip_rms_m_s"] < .02
                                 and stats["independent_lateral_slip_peak_m_s"] < .10))
              and stats["wheel_angle_integration_error_rad"] < 1e-8
              and np.min(clip["gripper_q"]) >= 0 and np.max(clip["gripper_q"]) <= spec.finger_travel
              and stats["quaternion_min_consecutive_dot"] > 0
              )
    if interaction is not None:
        stats["geometric_checks_passed"] = bool(check_collisions and passes and orientation_error.max() < 1e-4
                                                and stats["independent_tcp_fk_max_m"] < 1e-5)
        return stats, []
    rows = []
    for ball, group in event_groups(events).items():
        if "grasp_end" not in group:
            continue
        first, last, lift = (group[k] for k in ("descend_start", "grasp_end", "lift_end"))
        grip = slice(first, last + 1)
        tcp_pos = actual_pose[:, :3]
        tcp_vel = clip.get("grasp_center_velocity_world", clip["ee_velocity_world"])[:, :3]
        base_speed = np.linalg.norm(clip["base_lin_vel"][grip, :2], axis=1)
        reference_ball_vel = clip["ball_reference_velocities"][first:last, ball]
        close_slice = slice(group["grasp_start"], last)
        window_start = group["pregrasp"]
        safe = group.get("safe_lift", lift)
        along = clip["base_pos"][last, :2] - clip["base_pos"][first, :2]
        direction = np.array([np.cos(clip["base_rpy"][first, 2]), np.sin(clip["base_rpy"][first, 2])])
        prepare = group.get("prepare", window_start)
        carry = group.get("carry_ready", lift)
        manipulation = slice(prepare, carry + 1)
        close = slice(group["grasp_start"], last + 1)
        # A continuous approach may advance during DESCEND. Its
        # stationary-target constraint begins at the jaw-closing event.
        arm_phases = clip.get("arm_phase", clip["task_phase"])
        continuous_approach = arm_phases[first] == "ARM_APPROACH"
        stationary = close if continuous_approach else grip
        deploy = group.get("arm_deploy_start", prepare)
        pregrasp_start = deploy if continuous_approach else window_start
        if not continuous_approach:
            pregrasp_frames = np.flatnonzero(arm_phases[deploy:window_start + 1] == "PRE_GRASP")
            if len(pregrasp_frames):
                pregrasp_start = max(deploy, deploy + pregrasp_frames[0] - 1)
        phases = {"pregrasp": slice(pregrasp_start, first + 1), "descend": slice(first, group["grasp_start"] + 1),
                  "closure": close, "safe_lift": slice(last, safe + 1)}
        row = {
            **centered_grasps[ball],
            "link5_downward_angle_deg": float(link5_pitch[group["grasp_start"]]),
            "min_link5_to_body_during_pick_m": float(arm_clearance[manipulation, 1].min()),
            **{f"min_link{link}_to_body_during_{phase}_m": float(arm_clearance[window, i].min())
               for phase, window in phases.items() for i, link in enumerate((4, 5, 6))},
            "min_pick_base_speed_m_s": float(np.linalg.norm(clip["base_lin_vel"][manipulation, :2], axis=1).min()),
            "min_pick_wheel_rate_rad_s": float(abs(clip["wheel_qd"][manipulation]).min()),
            "min_grasp_forward_speed_m_s": float(np.min(clip["base_lin_vel"][grip, :2] @ direction)),
            "forward_grasp_displacement_m": float(along @ direction),
            "four_wheel_grasp_support": bool(mask[window_start:safe + 1].all()),
            "target_error_m": float(np.linalg.norm(tcp_pos[last] - clip["ball_initial_positions"][ball])),
            "safe_lift_height_m": float(tcp_pos[safe, 2] - tcp_pos[last, 2]),
            "ball_id": ball, "grasp_window_s": (last - first) * dt,
            "tracking_window_s": (lift - window_start) * dt,
            "tracking_window_displacement_m": float(np.linalg.norm(
                clip["base_pos"][lift, :2] - clip["base_pos"][window_start, :2])),
            "min_base_speed_m_s": float(base_speed.min()), "mean_base_speed_m_s": float(base_speed.mean()),
            "base_displacement_m": float(np.linalg.norm(clip["base_pos"][last, :2] - clip["base_pos"][first, :2])),
            "pregrasp_tcp_error_m": float(tcp_error[group["pregrasp"]]),
            "grasp_tcp_error_m": float(tcp_error[last]),
            "grasp_orientation_error_rad": float(orientation_error[last]),
            "peak_horizontal_tcp_speed_m_s": float(np.max(np.linalg.norm(tcp_vel[stationary, :2], axis=1))),
            "peak_relative_tcp_speed_close_m_s": float(np.max(np.linalg.norm(
                tcp_vel[close_slice] - reference_ball_vel[group["grasp_start"] - first:], axis=1))),
            "max_lateral_slip_m_s": float(np.max(abs(clip["lateral_slip_residual"][grip]))),
            "gripper_closing_s": (last - group["grasp_start"]) * dt,
            "min_finger_ground_clearance_m": float(finger_floor[grip].min()),
            "lift_height_m": float(tcp_pos[lift, 2] - tcp_pos[last, 2]),
            "min_joint_margin_rad": float(margin[grip].min()),
        }
        if "release" in group:
            f = group["release"]
            row.update({"release_position_m": clip["ball_reference_positions"][f, ball].tolist(),
                        "release_velocity_m_s": clip["ball_reference_velocities"][f, ball].tolist(),
                        "release_base_speed_m_s": float(np.linalg.norm(clip["base_lin_vel"][f, :2])),
                        "predicted_landing_position_m": clip["ball_reference_positions"][-1, ball].tolist(),
                        "in_basket": bool(clip["ball_in_basket_reference"][-1, ball])})
        rows.append(row)
    stats["completed_reference_picks"] = len(rows)
    stats["completed_reference_places"] = sum(r.get("in_basket", False) for r in rows)
    stats["moving_release_reference_count"] = sum(r.get("release_base_speed_m_s", 0.) > .01 for r in rows)
    stats["collision_scope"] = ("MuJoCo URDF primitives and convex hulls, calibrated mating-housing exclusions, "
                                "floor, basket and ball contacts; 0.7 mm penetration reporting tolerance")
    timeline_errors = []
    time = clip["time"]
    attached = clip["object_attached_reference"]
    collected = clip["ball_in_basket_reference"]
    if any(event["frame"] < 0 or event["frame"] >= len(time)
           or abs(time[event["frame"]] - event["time_s"]) > 1e-8 for event in events):
        timeline_errors.append("event_time_alignment")
    identities = [(event["ball_id"], event["name"]) for event in events]
    if len(set(identities)) != len(identities):
        timeline_errors.append("duplicate_task_events")
    if np.any(attached.sum(axis=1) > 1) or np.any(attached & collected):
        timeline_errors.append("invalid_object_state")
    if np.any(np.diff(collected.astype(np.int8), axis=0) < 0):
        timeline_errors.append("collected_ball_reappeared")
    for ball, group in event_groups(events).items():
        if "grasp_end" not in group:
            continue
        trace = np.flatnonzero(attached[:, ball])
        expected = np.arange(group["grasp_end"], group.get("release", len(time)))
        if not np.array_equal(trace, expected):
            timeline_errors.append(f"ball_{ball}_attachment_window")
    landing = clip["ball_reference_positions"][-1]
    basket = np.asarray(scene["basket_pose"][:3])
    for ball in np.flatnonzero(collected[-1]):
        radius = scene["balls"][ball]["radius"]
        if (np.any(abs(landing[ball, :2] - basket[:2]) + radius >= np.asarray(scene["basket_inner_size"]) / 2)
                or abs(landing[ball, 2] - basket[2] - scene["basket_thickness"] - radius) > .001):
            timeline_errors.append(f"ball_{ball}_outside_basket")
        settled = np.flatnonzero(collected[:, ball])[0]
        if np.max(np.linalg.norm(clip["ball_reference_positions"][settled:, ball] - landing[ball], axis=1)) > .001:
            timeline_errors.append(f"ball_{ball}_moves_after_landing")
    for ball, group in event_groups(events).items():
        sequence = [group[name] for name in ("prepare", "pregrasp", "descend_start", "grasp_start", "grasp_end",
                                             "safe_lift", "lift_end", "carry_ready", "place_start", "place_ready",
                                             "release", "settled", "retract_end") if name in group]
        if any(a >= b for a, b in zip(sequence, sequence[1:])):
            timeline_errors.append(f"ball_{ball}_event_order")
        if "release" in group:
            if not collected[-1, ball] or "grasp_end" not in group:
                timeline_errors.append(f"ball_{ball}_incomplete_release")
            if "settled" in group and not collected[group["settled"], ball]:
                timeline_errors.append(f"ball_{ball}_not_settled")
        elif collected[-1, ball]:
            timeline_errors.append(f"ball_{ball}_collected_without_release")
    timeline_errors += drop_audit(clip, scene, event_groups(events))
    if np.any(arm.tcp - arm.control_tcp):
        for ball, geometry in centered_grasps.items():
            if geometry["ball_to_contact_pair_center_m"] > .001:
                timeline_errors.append(f"ball_{ball}_jaw_contact_center_alignment")
            if any(abs(geometry[f"{side}_ball_to_jaw_surface_gap_m"]) > .001 for side in ("left", "right")):
                timeline_errors.append(f"ball_{ball}_pad_surface_gap")
    stats["task_event_errors"] = timeline_errors
    releases = sum("release" in group for group in event_groups(events).values())
    stats["dynamic_grasp_reference_count"] = sum(
        row["min_grasp_forward_speed_m_s"] > .01 and row["forward_grasp_displacement_m"] > 0
        and row["peak_horizontal_tcp_speed_m_s"] < .003 and row["four_wheel_grasp_support"]
        and row["target_error_m"] < .001 for row in rows)
    stats["kinematic_quality_checked"] = check_collisions
    stats["geometric_checks_passed"] = bool(
        check_collisions and passes and not timeline_errors and releases == stats["completed_reference_places"]
        and (expected_picks is None or expected_picks == len(rows))
        and (expected_places is None or expected_places == releases)
        and (not dynamic or stats["dynamic_grasp_reference_count"] == len(rows)))
    stats["contact_gait"] = "diagonal" if diagonal else clip.get("contact_gait", np.asarray("crawl")).item()
    stats["kinematic_validation_status"] = ("dynamic_candidate" if geom["diagonal_support_frames"] else "passed"
                                            ) if stats["geometric_checks_passed"] else "failed"
    return stats, rows


def audit_episode(directory):
    """Reload and audit a complete archive using a fresh model and FK state."""
    import yaml

    from .kinematics import ArmIK
    from .scene import Robot, read_json

    scene = read_json(directory / "scene.json")
    events = read_json(directory / "task_events.json")
    config = yaml.safe_load((directory / "config_snapshot.yaml").read_text())
    manifest = directory / "manifest.json"
    stage = read_json(manifest).get("stage") if manifest.is_file() else None
    counts = {"episode": (len(scene["balls"]), len(scene["balls"])), "single_ball": (1, 1),
              "dynamic_grasp": (1, 0), "grasp": (1, 0), "locomotion": (0, 0)}
    picks, places = counts.get(stage, (None, None))
    robot = Robot(scene)
    motion = config["motion"]
    arm = ArmIK(robot, grasp_center=motion.get("grasp_center", "legacy_tcp"),
                grasp_center_offset_tool_m=motion.get("grasp_center_offset_tool_m"))
    with np.load(directory / "episode.npz", allow_pickle=False) as clip:
        quality, rows = audit(robot, arm, dict(clip), scene, events, motion["dt"],
                              expected_picks=picks, expected_places=places,
                              dynamic=stage in ("episode", "single_ball", "dynamic_grasp"))
    return {"quality": quality, "grasp_metrics": rows}


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    args = parser.parse_args()
    result = audit_episode(args.episode)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["quality"]["geometric_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
