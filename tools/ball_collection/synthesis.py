"""Convert task-space references to whole-body joint and object traces."""

from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from .contact_planner import (
    backward_rate, body_command, plan_contacts, plan_wheel_rates, support_correction, support_margin,
)
from .quality_check import event_groups
from .scene import wxyz
from .task_planner import predicted_drop
from .trajectories import angular_velocity, derivative, stationary_target_approach


def continuous_quat(rotation):
    quat = wxyz(Rotation.from_matrix(rotation))
    switch = np.where(np.sum(quat[:-1] * quat[1:], axis=1) < 0, -1, 1)
    quat[1:] *= np.cumprod(switch)[:, None]
    return quat


def object_trace(clip, events, scene, dt):
    initial = np.asarray([b["position"] for b in scene["balls"]]).reshape(-1, 3)
    position = np.broadcast_to(initial, (len(clip["time"]), *initial.shape)).copy()
    attached = np.zeros(position.shape[:2], dtype=bool)
    in_basket = np.zeros_like(attached)
    tcp = clip.get("grasp_center_pose_actual_world", clip["ee_pose_actual_world"])[:, :3]
    tcp_velocity = clip.get("grasp_center_velocity_world", clip["ee_velocity_world"])[:, :3]
    basket = np.asarray(scene["basket_pose"][:3])
    half = np.asarray(scene["basket_inner_size"]) / 2
    landings = []
    release_velocities = {}
    for ball, group in event_groups(events).items():
        if "grasp_end" not in group:
            continue
        attach = group["grasp_end"]
        if np.linalg.norm(tcp[attach] - initial[ball]) > .001:
            raise ValueError(f"Ball {ball} misses its TCP attachment position")
        end = group.get("release", len(position))
        attached[attach:end, ball] = True
        # The nominal grasp transform is identity translation at the pad TCP.
        position[attach:end, ball] = tcp[attach:end]
        if end == len(position):
            continue
        radius = scene["balls"][ball]["radius"]
        floor_center = basket[2] + scene["basket_thickness"] + radius
        p0, v0 = tcp[end], tcp_velocity[end]
        flight_time, landing = predicted_drop(p0, v0, floor_center)
        if p0[2] < basket[2] + scene["basket_height"] + radius:
            raise ValueError(f"Ball {ball} is released below the safe rim height")
        if np.any(np.abs(landing[:2] - basket[:2]) + radius >= half):
            raise ValueError(f"Ball {ball} predicted landing {landing} is outside the basket")
        if any(np.linalg.norm(landing - p) < radius + old_r for p, old_r in landings):
            raise ValueError(f"Ball {ball} predicted landing overlaps a collected ball")
        landings.append((landing, radius))
        tau = np.arange(len(position) - end) * dt
        t = np.minimum(tau, flight_time)
        position[end:, ball] = p0 + t[:, None] * v0 - .5 * 9.81 * t[:, None]**2 * [0, 0, 1]
        release_velocities[ball, end] = v0.copy()
        in_basket[end:, ball] = tau >= flight_time
    velocity = derivative(position, dt)
    for (ball, frame), value in release_velocities.items():
        velocity[frame, ball] = value
    timestamps = np.array([e["time_s"] for e in events], dtype=np.float64)
    group = event_groups(events)
    grasp_frames = [g["grasp_end"] for g in group.values() if "grasp_end" in g]
    release_frames = [g["release"] for g in group.values() if "release" in g]
    return {
        "ball_initial_positions": initial, "ball_reference_positions": position,
        "ball_reference_velocities": velocity, "object_attached_reference": attached,
        "ball_in_basket_reference": in_basket, "basket_pose": np.asarray(scene["basket_pose"], dtype=np.float64),
        "grasp_pose_world": clip["ee_pose_reference_world"][grasp_frames],
        "release_pose_world": clip["ee_pose_reference_world"][release_frames],
        "event_timestamps": timestamps,
    }


def payload_com(robot_mass, robot_com, positions, attached, masses):
    load = attached * masses
    return ((robot_mass * robot_com + (load[..., None] * positions).sum(axis=-2))
            / (robot_mass + load.sum(axis=-1, keepdims=True)))


def synthesize(robot, leg, arm, clip, events, scene, dt, contact=None, *,
               objects=object_trace, obstacles=None, initial=None):
    timings = {}
    gait = contact.get("gait", "crawl") if contact is not None else "legacy_scrub"
    rotation = clip.pop("base_rotation")
    nominal_base = clip["base_pos"].copy()
    base = nominal_base.copy()
    yaw = clip["base_rpy"][:, 2]
    floor = scene["floor_height"]
    ee_position = clip.pop("ee_position")
    ee_rotation = clip.pop("ee_rotation")
    approaches = clip.pop("arm_approaches", ())
    weight = clip.get("tcp_body_weight", np.ones(len(base)))
    locked = clip.get("contact_locked", np.zeros(len(base), dtype=bool)).copy()
    ball_events = event_groups(events) if "balls" in scene else {}
    for group in ball_events.values():
        if "pregrasp" in group:
            locked[max(0, group["prepare"] if "prepare" in group else group["pregrasp"] - 15):
                   group.get("pick_support_end", group.get("lift_end", group["grasp_end"])) + 1] = True
        if "place_ready" in group:
            locked[group.get("place_start", group["place_ready"]):group["settled"] + 1] = True
    start = perf_counter()
    if contact is None:
        wheel_target, _ = leg.targets(base, rotation, yaw, floor)
        wheel_xy = wheel_target[..., :2]
        clearance = np.zeros(wheel_xy.shape[:-1])
    else:
        if obstacles is None:
            centers = np.array([b["position"][:2] for b in scene["balls"]]).reshape(-1, 2)
            radii = np.array([b["radius"] for b in scene["balls"]])
            if scene.get("obstacles_enabled", True):
                centers = np.vstack([centers, scene["basket_pose"][:2]])
                basket_radius = np.linalg.norm(np.asarray(scene["basket_inner_size"]) / 2)
                radii = np.r_[radii, basket_radius]
            obstacles = (centers, radii) if len(centers) else ()
            if any("place_runway_start" in group for group in ball_events.values()):
                # A picked ball no longer blocks a tread at its old ground
                # position. Keep the other balls and basket in the swing
                # planner; the full collision audit checks the carried ball.
                active = np.ones((len(base), len(centers)), dtype=bool)
                for ball, group in ball_events.items():
                    if "grasp_end" in group:
                        active[group["grasp_end"]:, ball] = False
                obstacles = (np.broadcast_to(centers, (len(base), *centers.shape)), radii, active)
        # Calibration and earlier audits share this MjData and leave arbitrary poses.
        # Seed scheduling with a fresh FK of the actual first reference pose.
        if initial is None:
            _, legs = leg.targets(base[:1], rotation[:1], yaw[:1], floor)
            initial_leg, initial_arm = legs[0], robot.spec.home_arm
        else:
            initial_leg, initial_arm = initial["leg_q"], initial["arm_q"]
        robot.set_pose(np.r_[base[0], continuous_quat(rotation[:1])[0]], initial_leg,
                       np.zeros(4), initial_arm, clip["gripper_q"][0])
        com_offset = rotation[0].T @ (robot.data.subtree_com[robot.base] - base[0])
        wheel_xy, clearance = plan_contacts(leg, base, rotation, yaw, floor, dt, contact, locked=locked,
                                            obstacles=obstacles,
                                            com_offset=com_offset,
                                            initial_contact=None if initial is None else initial["contact"])
    timings["contact_plan_s"] = perf_counter() - start
    correction = np.zeros_like(base)
    clip["base_quat"] = continuous_quat(rotation)
    clip["base_ang_vel"] = angular_velocity(rotation, dt)
    base_ang_acc = derivative(clip["base_ang_vel"], dt)
    clip["gripper_qd"] = derivative(clip["gripper_q"], dt)
    clip["gripper_opening"] = arm.neutral_gap + clip["gripper_q"].sum(axis=1)
    clip["gripper_command"] = clip["gripper_q"].mean(axis=1) / robot.spec.finger_travel
    timings.update(leg_ik_s=0., wheel_rate_s=0., piper_ik_s=0., fk_and_objects_s=0.)
    nominal_centers, nominal_legs, nominal_valid = leg.targets_from_wheel_xy(base, rotation, wheel_xy, clearance, floor)
    nominal_abad = nominal_legs.reshape(-1, 4, 3)[..., 0]
    lateral = np.c_[-np.sin(yaw), np.cos(yaw)]
    for attempt in range(6):
        start = perf_counter()
        base = nominal_base + correction
        clip["base_pos"] = base
        clip["base_lin_vel"] = derivative(base, dt)
        if attempt == 0:
            wheel_target, leg_q, valid = nominal_centers, nominal_legs, nominal_valid
        else:
            adjusted_xy = wheel_xy.copy()
            for _ in range(5):
                wheel_target, leg_q, valid = leg.targets_from_wheel_xy(base, rotation, adjusted_xy, clearance, floor)
                abad_shift = leg_q.reshape(-1, 4, 3)[..., 0] - nominal_abad
                tread_shift = leg.radius * abad_shift
                adjusted_xy = wheel_xy - tread_shift[..., None] * lateral[:, None]
        if not valid.all():
            frame, index = np.argwhere(~valid)[0]
            raise ValueError(f"Wheel target outside {robot.spec.name} workspace at frame {frame}, wheel {index}, correction pass {attempt}")
        clip.update({"wheel_center_target": wheel_target, "leg_q": leg_q, "leg_qd": derivative(leg_q, dt)})
        timings["leg_ik_s"] += perf_counter() - start

        start = perf_counter()
        clip.update(plan_wheel_rates(leg, wheel_target, rotation, clip["base_ang_vel"], leg_q, dt, clearance))
        timings["wheel_rate_s"] += perf_counter() - start

        start = perf_counter()
        corrected_ee = ee_position + correction * weight[:, None]
        reference_local = np.einsum("tji,tj->ti", rotation, corrected_ee - base)
        orientation_local = rotation.swapaxes(-1, -2) @ ee_rotation
        reference_axes = ee_rotation
        if approaches:
            # Direct approach targets replace the legacy correction on
            # these frames and use the chassis state of this support pass.
            reference_axes = ee_rotation.copy()
            base_acc = derivative(clip["base_lin_vel"], dt)
            for first, last, carry, goal, edge_lift in approaches:
                frames = slice(first, last + 1)
                local, axes = stationary_target_approach(
                    base[frames], rotation[frames], clip["base_lin_vel"][frames], base_acc[frames],
                    clip["base_ang_vel"][frames], base_ang_acc[frames], carry, goal, dt, edge_lift_m=edge_lift)
                reference_local[frames], orientation_local[frames] = local, axes
                corrected_ee[frames] = base[frames] + (rotation[frames] @ local[..., None])[..., 0]
                reference_axes[frames] = rotation[frames] @ axes
        arm_q = np.empty((len(base), 6))
        previous = robot.spec.home_arm if initial is None else initial["arm_q"]
        for frame in range(len(base)):
            try:
                previous = arm_q[frame] = arm.solve(reference_local[frame], orientation_local[frame], previous)
            except ValueError as exc:
                raise ValueError(f"Frame {frame}, {clip['task_phase'][frame]}: {exc}") from exc
        clip["arm_q"] = arm_q
        clip["arm_qd"] = derivative(arm_q, dt)
        timings["piper_ik_s"] += perf_counter() - start

        start = perf_counter()
        tcp = np.empty_like(ee_position)
        tcp_rotation = np.empty_like(ee_rotation)
        wheel_fk = np.empty_like(wheel_target)
        com = np.empty_like(base)
        for frame in range(len(base)):
            robot.set_pose(np.r_[base[frame], clip["base_quat"][frame]], leg_q[frame], clip["wheel_q"][frame],
                           arm_q[frame], clip["gripper_q"][frame])
            wheel_fk[frame] = robot.data.xpos[robot.wheel_bodies]
            com[frame] = robot.data.subtree_com[robot.base]
            tcp[frame], tcp_rotation[frame] = arm.pose(robot.data)
        clip["wheel_center_fk"] = wheel_fk
        reference_quat = continuous_quat(reference_axes)
        actual_quat = continuous_quat(tcp_rotation)
        angular = angular_velocity(tcp_rotation, dt)
        offset = arm.tcp - arm.control_tcp
        if np.any(offset):
            # Preserve the controller-facing TCP and export the ball center
            # as a second point on the same rigid tool.
            clip["grasp_center_from_control_tcp_m"] = offset
            clip["grasp_center_pose_reference_world"] = np.c_[corrected_ee, reference_quat]
            clip["grasp_center_pose_actual_world"] = np.c_[tcp, actual_quat]
            clip["grasp_center_velocity_world"] = np.c_[derivative(tcp, dt), angular]
            corrected_ee = corrected_ee - reference_axes @ offset
            tcp = tcp - tcp_rotation @ offset
        clip["ee_pose_reference_world"] = np.c_[corrected_ee, reference_quat]
        clip["ee_pose_actual_world"] = np.c_[tcp, actual_quat]
        clip["ee_velocity_world"] = np.c_[derivative(tcp, dt), angular]
        clip.update(objects(clip, events, scene, dt))
        mass = robot.model.body_subtreemass[robot.base]
        if "balls" in scene:
            attached_load = clip["object_attached_reference"][..., None] * clip["ball_reference_positions"]
            count = clip["object_attached_reference"].sum(axis=1, keepdims=True)
            load = scene["ball_mass"]
            clip["com_pos"] = (mass * com + load * attached_load.sum(axis=1)) / (mass + load * count)
        else:
            clip["com_pos"] = payload_com(mass, com, clip["object_reference_poses"][..., :3],
                                          clip["payload_attached_reference"], clip["object_masses"])
        mask, points, com = clip["contact_mask"], clip["contact_point"], clip["com_pos"]
        clip["support_margin"] = support_margin(points, com, mask)
        timings["fk_and_objects_s"] += perf_counter() - start
        if gait != "crawl" or clip["support_margin"].min() >= contact["support_goal_m"] * .7 or attempt == 5:
            break
        correction += support_correction(points, com, mask, locked, dt, contact)
        magnitude = np.linalg.norm(correction, axis=1, keepdims=True)
        correction /= np.maximum(1, magnitude / contact["correction_limit_m"])

    causal = contact is not None and contact.get("scheduler") == "causal"
    command = body_command((backward_rate if causal else derivative)(nominal_base, dt), yaw, dt, causal=causal)
    clip["base_command_body"] = command
    clip["base_velocity_reference"] = clip["base_lin_vel"]
    clip["base_acceleration_reference"] = derivative(clip["base_lin_vel"], dt)
    clip["base_lin_acc"] = clip["base_acceleration_reference"]
    clip["base_ang_acc"] = base_ang_acc
    clip["base_nominal_pos"] = nominal_base
    clip["path_progress"] = np.r_[0., np.cumsum(np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1))]
    clip["support_correction"] = correction
    clip["contact_locked"] = locked
    clip["contact_gait"] = np.asarray(gait)
    swing_mode = "ROLLING_DIAGONAL" if gait == "diagonal" else "ROLLING_CRAWL"
    clip["contact_mode"] = np.where(clip["contact_mask"].all(axis=1), "FOUR_WHEEL_ROLL", swing_mode).astype("<U20")
    if contact is None:
        scrub = (abs(command[:, 1]) > .015) | (abs(command[:, 2]) > .05)
        clip["contact_mode"][scrub] = "FOUR_WHEEL_SCRUB"
    return clip, timings
