"""Pick up, reorient and place bottles using shared whole-body primitives."""

import numpy as np
from scipy.spatial.transform import Rotation

from tools.ball_collection.navigation import heading
from tools.ball_collection.scene import wxyz
from tools.ball_collection.task_planner import Timeline
from tools.ball_collection.trajectories import smootherstep

from .primitives import base_at, world
from .scene import inverse, pose, rotation, supported_bottom, transform
from .task_templates import entity, part, table


def bottle_scene(task, seed, config):
    source, target = (config[key] for key in ("source", "target"))
    height, radius = config["bottle"]["height_m"], config["bottle"]["diameter_m"] / 2
    body_top = .67 * height
    support = (source["height_m"], target["height_m"])
    support_types = "_to_".join("table" if level > 0 else "floor" for level in support)
    if task != f"bottle_{support_types}" or min(support) < 0.:
        raise ValueError(f"Support heights {support} do not match {task}")
    source_pose, target_pose = [pose([*item["xy"], level + height / 2])
                                for item, level in zip((source, target), support)]
    green = (.24, .49, .41, 1.)
    teal = (.11, .28, .24, 1.)
    parts = [part("body", "cylinder", [radius, body_top / 2], [0, 0, (body_top - height) / 2], color=green)]
    # Cylindrical steps are conservative around the tapered visual shoulder.
    profile = [(0., radius), (body_top, radius)]
    levels = [(.67, .73, .93, .82), (.73, .78, .82, .68), (.78, .83, .68, .49),
              (.83, .93, .49, .49), (.93, 1., .56, .56)]
    for index, (bottom, top, r0, r1) in enumerate(levels):
        color = teal if index == len(levels) - 1 else green
        parts.append(part(f"upper_{index}", "cylinder", [radius * max(r0, r1), (top - bottom) * height / 2],
                          [0, 0, (top + bottom - 1) * height / 2], color=color))
        if r0 * radius != profile[-1][1]:
            profile.append((bottom * height, r0 * radius))
        profile.append((top * height, r1 * radius))
    orientation = source.get("orientation", "upright")
    yaw = source.get("grasp_yaw_rad", source.get("table_yaw_rad", 0.))
    if orientation == "lying" and support[0] == 0.:
        source_pose = pose([*source["xy"], 0.], Rotation.from_euler("ZY", [yaw, np.pi / 2]))
        source_pose[2] += support[0] - supported_bottom(source_pose, parts)
    elif orientation != "upright":
        raise ValueError("Only floor bottles can start lying")
    bottle = entity("bottle", source_pose, *parts, support_height=support[0],
                    mass=config["bottle"]["mass_kg"], site_part="body",
                    bottle_visual=dict(profile=profile, height=height, body_rgba=green, cap_rgba=teal))
    furniture = []
    for name, item in (("source_table", source), ("target_table", target)):
        if item["height_m"] > 0:
            yaw = item["table_yaw_rad"]
            edge = np.asarray(item["xy"]) - item["bottle_inset_m"] * heading(yaw)
            furniture.append(table(name, *edge, item["height_m"], yaw=yaw))
    stand = config["stand_height_m"]
    initial_yaw = config.get("start_yaw_rad", 0.)
    initial = pose([*config["start_xy"], stand], Rotation.from_euler("z", initial_yaw))
    return dict(task_type=task, robot_id="go2w_piper", seed=seed, floor_height=0.,
                robot_initial_pose=initial.tolist(), initial_yaw=initial_yaw,
                source_orientation=orientation, height_transfer_type=config.get("height_transfer_type", "fixed"),
                static_entities=furniture, movable_objects=[bottle], articulated_objects=[],
                visualization={"style": "presentation", **config.get("visualization", {})},
                task_goals=[dict(entity_id="bottle", pose=target_pose.tolist(), support_height=support[1],
                                 reorient=orientation == "lying")])


def plan_bottle(scene, config, arm):
    obj = scene["movable_objects"][0]
    goal = scene["task_goals"][0]
    source, target = np.asarray(obj["pose"]), np.asarray(goal["pose"])
    motion = config["motion"]
    stand = scene["robot_initial_pose"][2]
    tilt = motion["bottle_tilt_rad"]
    axes_body = Rotation.from_euler("y", np.pi / 2 + tilt)
    spec = arm.robot.spec
    carry = (*arm.evaluate(spec.home_arm), True)
    if (axes_body.inv() * Rotation.from_matrix(carry[1])).magnitude() > 1e-4:
        raise ValueError("Carry joint configuration must keep the bottle upright")
    plan = Timeline(scene, motion, carry, config["navigation"], finger_travel=arm.robot.spec.finger_travel)
    plan.ball = 0
    plan.add("NAVIGATE", .10, stop_reason="task_start")
    height = obj["bottle_visual"]["height"]
    grasp_z = motion["grasp_height_fraction"] * height - height / 2
    diameter = 2 * obj["parts"][0]["size"][0]
    jaws = (diameter - arm.neutral_gap) / 2 + (.0005 if goal["reorient"] else 0.)
    if not 0 < jaws < arm.robot.spec.finger_travel - .008:
        raise ValueError(f"Bottle diameter {diameter:.3f} m leaves insufficient jaw clearance")

    source_config = config["source"]
    yaw_pick = source_config.get("grasp_yaw_rad", source_config.get("table_yaw_rad", 0.))
    yaw_rotation = Rotation.from_euler("z", yaw_pick)
    pick_axes = rotation(source) * axes_body if goal["reorient"] else yaw_rotation * axes_body
    grip_offset = [-motion["lying_grasp_offset_m"] if goal["reorient"] else 0., 0., grasp_z]
    pick = pose(transform(source, pose(grip_offset))[:3], pick_axes)
    goal["grasp_site"] = transform(inverse(source), pick).tolist()
    control_pick = pose(pick[:3] + pick_axes.apply(arm.control_tcp - arm.tcp), pick_axes)
    goal["control_grasp_site"] = transform(inverse(source), control_pick).tolist()
    goal["hold_slide_m"] = jaws
    obj["contact_point_in_tool"] = arm.tcp.tolist()
    # On a table, complete chassis braking at the interaction itself so
    # the arm can settle monotonically at the tabletop contact.
    speed = motion["interaction_speed_m_s"] if obj["support_height"] == 0 else 0.
    entry_speed = motion["approach_entry_speed_m_s"]
    pick_time = motion["pick_approach_s"]
    place_time = motion["place_approach_s"]

    def interaction_base(tcp, yaw, support_height, *, lying=False):
        if lying:
            height = motion["lying_base_height_m"]
            pitch = motion["lying_pitch_rad"]
            reach = motion["lying_reach_m"]
        elif support_height > 0.:
            # Fold the chassis for lower tables to keep the relative wrist height in range.
            height = np.clip(stand + .82 * (support_height - .45), .29, .43)
            pitch = 0.
            reach = motion["table_reach_m"]
        else:
            height = motion["floor_base_height_m"]
            pitch = motion["floor_pitch_rad"]
            reach = motion["floor_reach_m"]
        return base_at(plan, tcp, reach, yaw, height, pitch)

    def entry_pose(end, yaw, duration, terminal_speed):
        point = plan.base.copy()
        point[:2] = end[:2] - .5 * (entry_speed + terminal_speed) * duration * heading(yaw)
        return point

    pick_end = interaction_base(pick, yaw_pick, obj["support_height"], lying=goal["reorient"])
    entry = entry_pose(pick_end, yaw_pick, pick_time, speed)
    run_in = entry.copy()
    run_in[4] = yaw_pick
    direction = heading(yaw_pick)
    offset = entry[:2] - plan.base[:2]
    if np.linalg.norm(offset - (offset @ direction) * direction) > 1e-6 or offset @ direction < .13:
        staging = entry[:2] - .22 * direction
        plan.move(staging, "NAVIGATE")
    plan.turn(yaw_pick, "NAVIGATE")
    pick_end[4] = plan.base[4]
    run_in[4] = plan.base[4]
    plan.add("NAVIGATE", 0., base=run_in, speed=entry_speed, path=motion["travel_speed"])
    start = plan.frame
    plan.event("pregrasp")
    plan.add("APPROACH", pick_time, base=pick_end, speed=speed, arm=world(pick))
    plan.schedule_approach(start, plan.frame, carry, world(pick))
    plan.event("grasp_start")

    close_time = .72
    end = plan.base.copy()
    end[:2] += .5 * close_time * speed * heading(yaw_pick)
    plan.add("GRASP", close_time, base=end, jaws=jaws)
    plan.event("grasp_end")
    lifted = pick.copy()
    lifted[2] += motion["table_lift_height_m" if obj["support_height"] > 0 else "floor_lift_height_m"]
    if goal["reorient"]:
        lifted[2] = motion["lying_rotation_height_m"]
    lift_time = motion["lift_s"] if not goal["reorient"] else 2.0
    end = plan.base.copy()
    # Recover pitch as the bottle rises so the wrist retains joint-limit reserve.
    end[2] += .60 * (stand - end[2])
    end[3] *= .30
    plan.add("LIFT", lift_time, base=end, arm=world(lifted), stop_reason="safe_lift")
    plan.event("lift_end")
    carry_bottom_z = stand + carry[0][2] - (height / 2 + grasp_z)
    if obj["support_height"] > 0 and obj["support_height"] + .018 > carry_bottom_z:
        retreat = config["source"]["bottle_inset_m"] + diameter / 2 + .04
        backwards = retreat * heading(yaw_pick)
        end = plan.base.copy()
        end[:2] -= backwards
        lifted = lifted.copy()
        lifted[:2] -= backwards
        plan.add("CLEAR_SOURCE", 1.65, base=end, arm=world(lifted), stop_reason="source_table_clearance")
        plan.event("source_table_cleared")
    if goal["reorient"]:
        # Lift with a fixed grasp before rotating the entire attached bottle.
        upright = pose(lifted[:3] + motion["lying_upright_forward_m"] * np.r_[heading(yaw_pick), 0.],
                       yaw_rotation * axes_body)
        upright[2] += motion["lying_upright_rise_m"]
        plan.event("reorient_start")
        plan.add("REORIENT_UPRIGHT", motion["lying_reorient_s"], arm=world(upright),
                 stop_reason="safe_reorientation")
        plan.event("reorient_end")
        lifted = upright
        pick_axes = yaw_rotation * axes_body

    end = plan.base.copy()
    end[2:4] = [stand, 0.]
    def return_to_carry(start, axes):
        # A straight Cartesian chord can exceed J5 travel when folding back
        # to the rear-facing stance. Follow its continuous joint branch.
        base_axes = Rotation.from_euler("ZY", plan.base[[4, 3]]).as_matrix()
        start_q = arm.solve(base_axes.T @ (start[:3] - plan.base[:3]),
                            base_axes.T @ axes.as_matrix(), spec.home_arm, max_iterations=100)
        carry_q = np.asarray(spec.home_arm)

        def samples(u, base, rotation):
            joints = start_q + smootherstep(u)[:, None] * (carry_q - start_q)
            position = np.array([arm.evaluate(q)[0] for q in joints])
            return base[:, :3] + (rotation @ position[..., None])[..., 0], np.broadcast_to(
                axes.as_matrix(), rotation.shape)

        return samples

    plan.add("RECOVER", motion["recover_s"], base=end, arm=carry, tcp_samples=return_to_carry(lifted, pick_axes),
             stop_reason="safe_recovery")
    plan.event("carry_ready")

    delta = target[:2] - plan.base[:2]
    yaw_place = np.arctan2(delta[1], delta[0])
    # The bottle is axially symmetric. Select its final yaw on the
    # transport axis and use the original object-to-tool grasp transform.
    grasp_site = np.asarray(goal["grasp_site"])
    if not goal["reorient"]:
        grasp_site = pose([0, 0, grasp_z], axes_body)
    target = pose(target[:3], Rotation.from_euler("z", yaw_place))
    goal["pose"] = target.tolist()
    put = transform(target, grasp_site)
    place_end = interaction_base(put, yaw_place, goal["support_height"])
    speed = motion["interaction_speed_m_s"] if goal["support_height"] == 0 else 0.
    entry = entry_pose(place_end, yaw_place, place_time, speed)
    plan.event("align_start")
    forward_start = plan.transport_forward(entry[:2], yaw_place, entry_speed)
    plan.event("transport_start", frame=forward_start)
    plan.event("place_approach_start")
    start = plan.frame
    plan.add("PLACE", place_time, base=place_end, speed=speed, arm=world(put))
    edge_lift = max(0., goal["support_height"] + .037 - carry_bottom_z) if goal["support_height"] else 0.
    plan.schedule_approach(start, plan.frame, carry, world(put), edge_lift_m=edge_lift)
    plan.event("touchdown")

    release_time = .64
    end = plan.base.copy()
    end[:2] += .5 * speed * release_time * heading(yaw_place)
    plan.add("RELEASE", release_time, base=end, jaws=arm.robot.spec.finger_travel, stop_reason="supported_release")
    plan.event("release")
    away = put.copy()
    away[:2] -= motion["withdraw_m"] * heading(yaw_place)
    # Retreat horizontally before rising so the open gripper clears the upright bottle.
    end = plan.base.copy()
    end[:2] -= motion["withdraw_m"] * heading(yaw_place)
    plan.add("WITHDRAW", 1.5, base=end, arm=world(away), stop_reason="open_jaw_withdrawal")
    end = plan.base.copy()
    end[:2] -= .10 * heading(yaw_place)
    end[2:4] = [stand, 0.]
    plan.add("RETRACT", motion["recover_s"], base=end, arm=carry,
             tcp_samples=return_to_carry(away, rotation(away)), stop_reason="arm_recovery")
    plan.event("retract_end")
    plan.ball = -1
    plan.add("FINISH", .12, stop_reason="task_finish")

    clip = plan.serialize()
    clip["active_object_index"] = clip.pop("active_ball_id")
    clip["contact_locked"] = np.isin(clip["task_phase"], ["APPROACH", "GRASP", "LIFT", "REORIENT_UPRIGHT", "PLACE", "RELEASE", "WITHDRAW"])
    for event in plan.events:
        event["object_id"] = obj["entity_id"] if event.pop("ball_id") == 0 else ""
    return clip, plan.events


def export_metadata(clip, scene, robot, arm, dt):
    spec = robot.spec
    base_world = Rotation.from_quat(clip["base_quat"], scalar_first=True)
    ee_world = clip["ee_pose_actual_world"]
    ee_body = np.c_[base_world.inv().apply(ee_world[:, :3] - clip["base_pos"]),
                    wxyz(base_world.inv() * Rotation.from_quat(ee_world[:, 3:], scalar_first=True))]
    return dict(robot_id=np.asarray(spec.name), robot_configuration_version=np.asarray(spec.version),
                urdf_sha256=np.asarray(scene["urdf_sha256"]), leg_joint_names=np.asarray(spec.leg_joints),
                wheel_joint_names=np.asarray(spec.wheel_joints), arm_joint_names=np.asarray(spec.arm_joints),
                gripper_joint_names=np.asarray(spec.finger_joints), quaternion_order=np.asarray("wxyz"),
                tcp_tool_link=np.asarray(spec.tool_link), control_tcp_tool_m=arm.control_tcp,
                grasp_center_tool_m=arm.tcp, sample_rate_hz=np.asarray(1 / dt),
                object_initial_pose=np.asarray(scene["movable_objects"][0]["pose"]),
                object_target_pose=np.asarray(scene["task_goals"][0]["pose"]),
                source_support_height_m=np.asarray(scene["movable_objects"][0]["support_height"]),
                target_support_height_m=np.asarray(scene["task_goals"][0]["support_height"]),
                robot_initial_pose=np.asarray(scene["robot_initial_pose"]),
                seed=np.asarray(scene["seed"]), source_orientation=np.asarray(scene["source_orientation"]),
                height_transfer_type=np.asarray(scene["height_transfer_type"]), ee_pose_actual_body=ee_body)
