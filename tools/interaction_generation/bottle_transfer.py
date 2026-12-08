"""Place upright bottles between fixed supports using shared whole-body primitives."""

import numpy as np
from scipy.spatial.transform import Rotation

from tools.ball_collection.navigation import heading
from tools.ball_collection.scene import wxyz
from tools.ball_collection.task_planner import Timeline
from tools.ball_collection.trajectories import smootherstep

from .primitives import base_at, world
from .scene import inverse, pose, transform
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
    return dict(task_type=task, robot_id="go2w_piper", seed=seed, floor_height=0.,
                robot_initial_pose=[*config["start_xy"], stand, 1, 0, 0, 0],
                static_entities=furniture, movable_objects=[bottle], articulated_objects=[],
                visualization={"style": "presentation"},
                task_goals=[dict(entity_id="bottle", pose=target_pose.tolist(), support_height=support[1],
                                 reorient=False)])


def plan_bottle(scene, config, arm):
    obj = scene["movable_objects"][0]
    goal = scene["task_goals"][0]
    source, target = np.asarray(obj["pose"]), np.asarray(goal["pose"])
    motion = config["motion"]
    stand = scene["robot_initial_pose"][2]
    tilt = motion["bottle_tilt_rad"]
    axes_body = Rotation.from_euler("y", np.pi / 2 + tilt)
    carry = (*arm.evaluate(arm.robot.spec.home_arm), True)
    if (axes_body.inv() * Rotation.from_matrix(carry[1])).magnitude() > 1e-4:
        raise ValueError("Carry joint configuration must keep the bottle upright")
    plan = Timeline(scene, motion, carry, config["navigation"], finger_travel=arm.robot.spec.finger_travel)
    plan.ball = 0
    plan.add("NAVIGATE", .10, stop_reason="task_start")
    height = obj["bottle_visual"]["height"]
    grasp_z = motion["grasp_height_fraction"] * height - height / 2
    diameter = 2 * obj["parts"][0]["size"][0]
    jaws = (diameter - arm.neutral_gap) / 2
    if not 0 < jaws < arm.robot.spec.finger_travel - .008:
        raise ValueError(f"Bottle diameter {diameter:.3f} m leaves insufficient jaw clearance")

    yaw_pick = config["source"].get("table_yaw_rad", 0.)
    pick_axes = Rotation.from_euler("z", yaw_pick) * axes_body
    pick = pose(source[:3] + [0, 0, grasp_z], pick_axes)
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

    def interaction_base(tcp, yaw, support_height):
        on_table = support_height > 0.
        height = stand if on_table else motion["floor_base_height_m"]
        pitch = 0. if on_table else motion["floor_pitch_rad"]
        reach = motion["table_reach_m"] if on_table else motion["floor_reach_m"]
        return base_at(plan, tcp, reach, yaw, height, pitch)

    def entry_pose(end, yaw, duration, terminal_speed):
        point = plan.base.copy()
        point[:2] = end[:2] - .5 * (entry_speed + terminal_speed) * duration * heading(yaw)
        return point

    pick_end = interaction_base(pick, yaw_pick, obj["support_height"])
    entry = entry_pose(pick_end, yaw_pick, pick_time, speed)
    plan.turn(yaw_pick, "NAVIGATE")
    plan.add("NAVIGATE", 0., base=entry, speed=entry_speed, path=motion["travel_speed"])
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
    lift_time = motion["lift_s"]
    end = plan.base.copy()
    # Recover pitch as the bottle rises so the wrist retains joint-limit reserve.
    end[2] += .60 * (stand - end[2])
    end[3] *= .30
    plan.add("LIFT", lift_time, base=end, arm=world(lifted), stop_reason="safe_lift")
    plan.event("lift_end")

    end = plan.base.copy()
    end[2:4] = [stand, 0.]
    # Keep the bottle upright through recovery while the chassis changes pitch.
    def upright_recovery(u, base, rotation):
        target = base[:, :3] + rotation @ carry[0]
        position = lifted[:3] + smootherstep(u)[:, None] * (target - lifted[:3])
        return position, np.broadcast_to(pick_axes.as_matrix(), rotation.shape)

    plan.add("RECOVER", motion["recover_s"], base=end, arm=carry, tcp_samples=upright_recovery,
             stop_reason="safe_recovery")
    plan.event("carry_ready")

    delta = target[:2] - plan.base[:2]
    yaw_place = np.arctan2(delta[1], delta[0])
    place_axes = Rotation.from_euler("z", yaw_place) * axes_body
    put = pose(target[:3] + [0, 0, grasp_z], place_axes)
    place_end = interaction_base(put, yaw_place, goal["support_height"])
    speed = motion["interaction_speed_m_s"] if goal["support_height"] == 0 else 0.
    entry = entry_pose(place_end, yaw_place, place_time, speed)
    plan.event("align_start")
    forward_start = plan.transport_forward(entry[:2], yaw_place, entry_speed)
    plan.event("transport_start", frame=forward_start)
    plan.event("place_approach_start")
    start = plan.frame
    plan.add("PLACE", place_time, base=place_end, speed=speed, arm=world(put))
    plan.schedule_approach(start, plan.frame, carry, world(put))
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
    plan.add("RETRACT", motion["recover_s"], base=end, arm=carry, stop_reason="arm_recovery")
    plan.event("retract_end")
    plan.ball = -1
    plan.add("FINISH", .12, stop_reason="task_finish")

    clip = plan.serialize()
    clip["active_object_index"] = clip.pop("active_ball_id")
    clip["contact_locked"] = np.isin(clip["task_phase"], ["APPROACH", "GRASP", "LIFT", "PLACE", "RELEASE", "WITHDRAW"])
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
                ee_pose_actual_body=ee_body)
