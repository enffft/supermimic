"""Geometry-driven grasp and place templates reused across the frozen scene."""

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from .scene import FINGER_TRAVEL, HOME_ARM, wxyz
from .kinematics import stand_pose


def grasp_rotation(yaw, tilt, jaw_roll):
    approach = np.array([np.cos(tilt), 0., -np.sin(tilt)])
    closing = np.array([0., 1., 0.])
    orientation = np.column_stack([closing, np.cross(approach, closing), approach])
    return (Rotation.from_euler("z", yaw).as_matrix() @ orientation
            @ Rotation.from_euler("z", jaw_roll).as_matrix())


def grasp_base_position(ball_xy, offset, yaw):
    return np.asarray(ball_xy) - offset * np.array([np.cos(yaw), np.sin(yaw)])


def finger_clearance(robot, floor):
    model, data = robot.model, robot.data
    low = []
    for link in robot.spec.finger_links:
        if robot.spec.m1:
            geoms = [model.geom(f"{link}_visual_0").id]
        else:
            geoms = np.flatnonzero(model.geom_bodyid == model.body(link).id)
        for geom in geoms:
            mesh = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            vertices = model.mesh_vert[start:start + count]
            z = vertices @ data.geom_xmat[geom].reshape(3, 3)[2] + data.geom_xpos[geom, 2]
            low.append(float(z.min() - floor))
    return min(low)


def calibrate(robot, leg, arm, scene, config):
    """Probe a bounded interval in forward distance at three interaction heights."""
    radius = scene["balls"][0]["radius"]
    floor = scene["floor_height"]
    base = np.array([0., 0., config["pick_height"] + floor])
    pitch = Rotation.from_euler("y", config["pick_pitch"])
    base_rotation = pitch.as_matrix()
    orientation = grasp_rotation(0., config["grasp_tilt"], config["jaw_roll"])
    _, leg_q = leg.targets(base[None], base_rotation[None], np.zeros(1), floor)
    seed = np.array([0., 2.95, -1.7, -.85, 0., 3.04])
    # Match the real jaw triangle surfaces to the sphere. Use the farther
    # clearance of either jaw only for reporting the residual asymmetry.
    held_slide = brentq(lambda slide: min(arm.pad_surface_distances(slide)) - radius,
                        .001, FINGER_TRAVEL, xtol=1e-8)
    contact_points, surface_distances = arm.jaw_contacts(held_slide)
    neutral_gap = arm.neutral_gap
    if config.get("grasp_center") == "pad_midpoint":
        clearances = arm.grasp_jaw_floor_clearances(orientation, radius, held_slide)
        if min(clearances) < 0:
            raise ValueError(f"Centered grasp at {np.degrees(config['grasp_tilt']):.2f} deg intersects the floor: "
                             f"left/right jaw clearance {clearances[0] * 1000:.2f}/{clearances[1] * 1000:.2f} mm")
        if (max(abs(np.asarray(surface_distances) - radius)) > .001
                or np.linalg.norm(contact_points.mean(axis=0) - arm.tcp) > .001):
            raise ValueError("The grasp TCP does not align with symmetric sphere contact on both jaw surfaces")
        neutral_gap = (contact_points[1, 0] - contact_points[0, 0]) - 2 * held_slide
    heights = [radius, radius + config["pregrasp_height"], radius + config["lift_height"]]
    samples = []
    from .quality_check import CollisionAudit

    checker = CollisionAudit(robot)
    nominal_balls = np.array([item["position"] for item in scene["balls"]])

    def probe(distance):
        poses = []
        for height in heights:
            point = np.array([distance, 0., floor + height])
            q = arm.solve(base_rotation.T @ (point - base), base_rotation.T @ orientation, seed)
            jaws = held_slide if height != heights[1] else FINGER_TRAVEL
            balls = nominal_balls.copy()
            balls[0] = [distance, 0., floor + radius] if height == heights[1] else point
            robot.set_pose(np.r_[base, wxyz(pitch)], leg_q[0], np.zeros(4), q, [jaws] * 2, balls)
            failures = checker.contacts(0, height != heights[1])
            clearance = finger_clearance(robot, floor)
            if failures or clearance < 0:
                raise ValueError(f"clearance={clearance:.4g}, collision={failures[:3]}")
            poses.append({"height_m": height, "arm_q": q.tolist(), "finger_floor_m": clearance})
        return poses

    for distance in config["workspace_samples"]:
        try:
            samples.append({"distance_m": distance, "poses": probe(distance), "valid": True})
        except ValueError as exc:
            samples.append({"distance_m": distance, "error": str(exc), "valid": False})
    pick = probe(config["grasp_offset"])
    adjacent = next((i for i, item in enumerate(samples) if item["distance_m"] >= config["grasp_offset"]), None)
    if adjacent is None or adjacent == 0 or not all(s["valid"] for s in samples[adjacent - 1:adjacent + 1]):
        raise ValueError(f"Preferred grasp offset lacks a valid neighborhood: {samples}")
    lo, hi = adjacent - 1, adjacent
    while lo > 0 and samples[lo - 1]["valid"]:
        lo -= 1
    while hi < len(samples) - 1 and samples[hi + 1]["valid"]:
        hi += 1
    carry_position, carry_orientation = arm.evaluate(HOME_ARM)
    place_point = np.array([config["place_offset"], 0., config["release_height"]])
    carry_height = scene["robot_initial_pose"][2] - floor
    release_orientation = grasp_rotation(0., config.get("release_tilt", config["grasp_tilt"]),
                                         config.get("release_jaw_roll", config["jaw_roll"]))
    place_q = arm.solve(place_point - [0, 0, carry_height], release_orientation, seed)
    return {
        "preferred_grasp_offset": config["grasp_offset"], "valid_grasp_forward_interval":
            [samples[lo]["distance_m"], samples[hi]["distance_m"]],
        "preferred_body_height": config["pick_height"], "preferred_body_pitch": config["pick_pitch"],
        "valid_pregrasp_height": config["pregrasp_height"], "pick": pick,
        "workspace_samples": samples, "tcp_in_gripper_m": arm.control_tcp.tolist(),
        "main_pad_midpoint_in_gripper_m": arm.pad_midpoint.tolist(),
        "grasp_center_in_gripper_m": arm.tcp.tolist(),
        "grasp_center_from_control_tcp_m": (arm.tcp - arm.control_tcp).tolist(),
        "finger_pads_at_zero_slide_m": arm.pads.tolist(), "hold_slide_m": held_slide,
        "neutral_pad_gap_m": float(neutral_gap),
        "hold_pad_gap_m": float(neutral_gap + 2 * held_slide),
        "sphere_to_jaw_triangle_distance_m": surface_distances,
        "hold_contact_points_in_gripper_m": contact_points.tolist(),
        "open_pad_gap_m": float(neutral_gap + 2 * FINGER_TRAVEL),
        "carry": {"base_height_m": carry_height, "leg_q": stand_pose(carry_height + floor, floor).tolist(),
                  "arm_q": HOME_ARM.tolist(), "tcp_base_m": carry_position.tolist(),
                  "tcp_rotation_base": carry_orientation.tolist()},
        "pick_leg_q": leg_q[0].tolist(),
        "place": {"arm_q": place_q.tolist(), "tcp_base_xy_m": [config["place_offset"], 0.],
                  "release_height_m": config["release_height"], "tcp_rotation_world_yaw_zero": release_orientation.tolist()},
    }
