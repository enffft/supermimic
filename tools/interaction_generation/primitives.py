"""Compose navigation, rigid pick/place and constrained contacts on the shared timeline."""

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from tools.ball_collection.base_trajectory import speed_profile
from tools.ball_collection.grasp import grasp_rotation
from tools.ball_collection.navigation import heading
from tools.ball_collection.scene import FINGER_TRAVEL, HOME_ARM
from tools.ball_collection.task_planner import Timeline
from tools.ball_collection.trajectories import derivative, quintic_hermite, smootherstep, unwrap_near

from .scene import half_extent, inverse, joint_pose, pose, rotation, transform


def world(value):
    return value[:3], rotation(value).as_matrix(), False


def base_at(plan, point, distance, yaw, height, pitch):
    xy = np.asarray(point)[:2] - distance * heading(yaw)
    return np.array([*xy, height, pitch, unwrap_near(yaw, plan.base[4])])


def join_runway(plan, staging, speed, phase):
    """Preserve exit and entry velocities while bounding the planar twist."""
    start = plan.base[[0, 1, 4]]
    end = staging[[0, 1, 4]]
    delta = end - start
    if np.linalg.norm(delta[:2]) < .07:
        return False
    incoming = np.r_[plan.velocity[:2], 0.]
    outgoing = np.r_[speed * heading(end[2]), 0.]
    dt = plan.dt
    u = np.linspace(0, 1, 65)
    for seconds in np.arange(1., 10., .12):
        frames = round(seconds / dt)
        duration = frames * dt
        path = quintic_hermite(start, end, incoming, outgoing, 0., 0., duration, u)
        rate = quintic_hermite(start, end, incoming, outgoing, 0., 0., duration, u, 1)
        acceleration = quintic_hermite(start, end, incoming, outgoing, 0., 0., duration, u, 2)
        along = np.c_[np.cos(path[:, 2]), np.sin(path[:, 2])]
        forward = (rate[:, :2] * along).sum(axis=1)
        lateral = rate[:, 1] * along[:, 0] - rate[:, 0] * along[:, 1]
        if (abs(forward).max() > plan.config["travel_speed"] or abs(rate[:, 2]).max() > plan.config["turn_rate"]
                or abs(lateral).max() > plan.navigation["max_lateral_speed"]
                or np.linalg.norm(acceleration[:, :2], axis=1).max() > plan.config["travel_acceleration"]
                or abs(derivative(acceleration[:, :2], duration / (len(u) - 1))).max() > plan.config["travel_jerk"]):
            continue
        target = plan.base.copy()
        target[[0, 1, 4]] = end
        samples = quintic_hermite(start, end, incoming, outgoing, 0., 0., duration, np.linspace(0, 1, frames + 1))
        plan.add(phase, 0., base=target, speed=speed, navigation_samples=samples)
        return True
    return False


def runway(plan, staging, speed, phase):
    """Join the straight interaction runway with the existing SE(2) connector."""
    delta = staging[:2] - plan.base[:2]
    if np.linalg.norm(delta) <= .001:
        plan.turn(staging[4], phase)
        return
    direction = heading(staging[4])
    longitudinal = delta @ direction
    if (abs(staging[4] - plan.base[4]) < 1e-8 and
            np.linalg.norm(delta - longitudinal * direction) < 1e-8):
        target = plan.base.copy()
        target[:2] = staging[:2]
        if longitudinal * (plan.velocity[:2] @ direction) < -1e-8:
            brake = plan.base.copy()
            brake[:2] += .4 * plan.velocity[:2]
            plan.add(phase, .8, base=brake, stop_reason="direction_reversal")
        incoming = abs(plan.velocity[:2] @ direction)
        for terminal in ((speed, .75 * speed, .5 * speed, 0.) if longitudinal > 0. else (0.,)):
            try:
                speed_profile(abs((target[:2] - plan.base[:2]) @ direction), incoming, terminal,
                              plan.config["travel_speed"], plan.config["travel_acceleration"],
                              plan.config["travel_jerk"], plan.dt)
            except ValueError:
                continue
            plan.add(phase, 0., base=target, speed=terminal, path=plan.config["travel_speed"])
            return
        plan.connect(staging[:2], (), phase, staging[4], speed)
        return
    if not join_runway(plan, staging, speed, phase):
        plan.connect(staging[:2], (), phase, staging[4], speed)


def jaw_slide(arm, primitive, body_pose, tcp):
    if primitive["geometry"] == "sphere":
        return brentq(lambda opening: min(arm.pad_surface_distances(opening)) - primitive["size"][0],
                      .001, FINGER_TRAVEL, xtol=1e-8)
    width = 2 * half_extent(primitive["geometry"], primitive["size"], body_pose,
                            rotation(tcp).apply([1, 0, 0]))
    slide = (width - arm.neutral_gap) / 2
    if not 0. < slide < FINGER_TRAVEL - .008:
        raise ValueError(f"Grasp width {width:.3f} m lacks Piper jaw clearance")
    return float(slide)


def pick_and_place(plan, arm, bridge, obj, goal):
    source, target = np.asarray(obj["pose"]), np.asarray(goal["pose"])
    primitive = obj["parts"][0]
    yaw = goal["grasp_yaw"]
    low = obj["support_height"] < .10
    bottle = goal["reorient"]
    tilt = .45 if bottle else .95
    axes = Rotation.from_matrix(grasp_rotation(yaw, tilt, -.05))
    # Keep the gripper housing above the rear upper edge of a flat-sided box.
    offset_z = {"box": .015, "cylinder": .010}.get(primitive["geometry"], 0.)
    offset = Rotation.from_euler("z", yaw).apply([-.026 if bottle else 0., 0., offset_z])
    pick = pose(source[:3] + offset, axes)
    object_tcp = transform(inverse(source), pick)
    put = transform(target, object_tcp)
    jaws = jaw_slide(arm, primitive, source, pick)
    goal["grasp_site"] = object_tcp.tolist()
    goal["hold_slide_m"] = jaws
    pre = pick.copy()
    pre[2] += .085
    lift = pick.copy()
    lift[2] += .145
    height, pitch, reach = (.275, .19, .69) if low else (.39, .10, .705)
    if primitive["geometry"] == "sphere":
        reach = .711
    if bottle:
        height, pitch, reach = .35, .10, .727
    speed = .105
    descend_time, close_time, lift_time = .40, .32, .56
    start = base_at(plan, pick, reach + speed * (descend_time + close_time / 2), yaw, height, pitch)
    stage = start.copy()
    stage[:2] -= .20 * heading(yaw)
    runway(plan, stage, .16, "NAVIGATE_PICK")
    approach = (plan.base + start) / 2
    plan.add("PREPARE", .70, base=approach, speed=.13, arm=bridge)
    plan.add("PRE_GRASP", .88, base=start, speed=speed, arm=world(pre))
    plan.event("pregrasp")
    plan.add("DESCEND", descend_time, base=base_at(plan, pick, reach + speed * close_time / 2, yaw, height, pitch),
             speed=speed, arm=world(pick))
    plan.event("grasp_start")
    plan.add("GRASP", close_time, base=base_at(plan, pick, reach - speed * close_time / 2, yaw, height, pitch),
             speed=speed, jaws=jaws)
    plan.event("grasp_end")
    plan.add("LIFT", lift_time, base=base_at(plan, pick, reach - speed * (lift_time + close_time / 2), yaw, height, pitch),
             speed=speed, arm=world(lift))
    plan.event("lift_end")
    recovery_speed = .16 if low else -.10
    recovery_time = 1.08
    post = plan.base.copy()
    post[:2] += .5 * recovery_time * (speed + recovery_speed) * heading(yaw)
    post[2:4] = [plan.stand, 0.]
    if bottle:
        # The lifted world attitude transitions to the one required by the
        # upright goal through the real TCP and the shared arm IK.
        carry = (np.array([.49, 0., .078]), Rotation.from_euler("z", -goal.get("place_yaw", yaw)).as_matrix()
                 @ rotation(put).as_matrix(), True)
    else:
        carry = plan.carry
    plan.add("RECOVER", recovery_time, base=post, speed=recovery_speed, arm=bridge,
             stop_reason="" if low else "clear_source_table")
    carry_end = plan.base.copy()
    carry_time = 1.50 if bottle else 1.0
    carry_speed = .16 if low else -.10
    carry_velocity = carry_speed * heading(yaw)
    if bottle:
        # Start moving toward the destination as the bottle rotates in the gripper.
        carry_velocity = -.052 * heading(yaw) + .10 * heading(yaw + np.pi / 2)
    carry_end[:2] += .5 * carry_time * (plan.velocity[:2] + carry_velocity)
    plan.add("REORIENT" if bottle else "CARRY", carry_time, base=carry_end,
             velocity_end=carry_velocity, arm=carry,
             stop_reason="" if low else "clear_source_table")
    plan.event("carry_ready")

    yaw = goal.get("place_yaw", yaw)
    place_low = goal["support_height"] < .10
    # The higher front posture and shorter extension are used at raised targets.
    height, pitch, reach = (.308, .16, .70) if place_low else (.39, .10, .685)
    if bottle:
        reach = .510
    elif goal["support_height"] == .018:
        reach = .715
    place_speed = .045 if bottle else .067
    above = put.copy()
    above[2] += .055 if bottle else .115 if goal["support_height"] == .018 else .085
    entry = base_at(plan, put, reach + place_speed * .80, yaw, height, pitch)
    stage = entry.copy()
    stage[:2] -= .205 * heading(yaw)
    runway(plan, stage, .15, "TRANSPORT")
    midway = (plan.base + entry) / 2
    prep = carry if bottle else bridge
    plan.add("PLACE_PREPARE", .68, base=midway, speed=.13, arm=prep)
    plan.add("PRE_PLACE", .88, base=entry, speed=place_speed, arm=world(above))
    plan.event("preplace")
    at_surface = base_at(plan, put, reach + place_speed * .18, yaw, height, pitch)
    plan.add("PLACE", .62, base=at_surface, speed=0. if bottle else place_speed, arm=world(put))
    plan.event("touchdown")
    release_base = base_at(plan, put, reach + place_speed * .18 + .007 if bottle else reach - place_speed * .18,
                           yaw, height, pitch)
    release_speed = -.039 if bottle else place_speed
    plan.add("RELEASE", .36, base=release_base, speed=release_speed,
             jaws=FINGER_TRAVEL, stop_reason="upright_release_clearance" if bottle else "")
    plan.event("release")
    exit_pose = plan.base.copy()
    withdraw_time = .78
    withdraw_speed = -.095
    exit_pose[:2] += .5 * withdraw_time * (release_speed + withdraw_speed) * heading(yaw)
    withdraw_pose = above.copy()
    if bottle:
        withdraw_pose[:2] -= .026 * heading(yaw)
    plan.add("WITHDRAW", withdraw_time, base=exit_pose, arm=world(withdraw_pose), speed=withdraw_speed,
             stop_reason="" if bottle else "direction_reversal")
    back = exit_pose.copy()
    back[:2] -= .15 * heading(yaw)
    back[2:4] = [plan.stand, 0.]
    plan.add("RETRACT", 1.40, base=back, speed=-.13, arm=bridge)
    plan.event("retract_end")
    back = plan.base.copy()
    back[:2] -= .095 * heading(yaw)
    plan.add("CARRY_CLEAR", .72, base=back, speed=-.13, arm=plan.carry)


def tool_tip(arm, slide):
    """Find the frontmost collision-mesh vertex of the closed jaw in TCP coordinates."""
    arm.data.qpos[arm.robot.gripper] = slide
    point, axes = arm.evaluate(HOME_ARM)
    model, data = arm.robot.model, arm.data
    vertices = []
    for body_id in arm.robot.fingers:
        link = model.body(body_id).name
        geom = model.geom(f"{link}_collision_0").id
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        shape = model.mesh_vert[start:start + count]
        world_points = shape @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        vertices.extend((world_points - point) @ axes)
    arm.data.qpos[arm.robot.gripper] = 0.
    return np.asarray(vertices)


def constraint(plan, arm, bridge, obj, goal, *, following_button=False):
    initial = np.asarray(obj["pose"])
    site_local = np.asarray(obj["interaction_site"])
    site = transform(initial, site_local)
    mode = obj["mode"]
    axes = Rotation.from_matrix(grasp_rotation(0., obj["tool_tilt"], -.05))
    if mode == "pull":
        handle = next(part for part in obj["parts"] if part["id"] == obj["site_part"])
        jaws = jaw_slide(arm, handle, transform(initial, np.asarray(handle["pose"])), pose(site[:3], axes))
        tip = np.zeros(3)
    else:
        jaws = .004
        vertices = tool_tip(arm, jaws)
        tip = vertices[np.argmax(axes.apply(vertices)[:, 0])]
    tcp_start = pose(site[:3] - axes.apply(tip), axes)
    site_tcp = transform(inverse(site), tcp_start)
    goal["site_tcp"] = site_tcp.tolist()
    goal["tip_in_tcp"] = tip.tolist()
    goal["hold_slide_m"] = jaws

    if "joint" in obj:
        target = obj["joint"]["target"]

        def body_at(progress):
            return joint_pose(obj, progress * target)
    else:
        final = np.asarray(goal["pose"])

        def body_at(progress):
            return initial + progress[:, None] * (final - initial)

    def tcp_at(progress):
        return transform(transform(body_at(progress), site_local), site_tcp)

    reach, height, pitch = (.685, .295, .16) if mode == "push" else (.685, .39, .10)
    pre = tcp_start.copy()
    pre[0] -= .072
    anchor = base_at(plan, tcp_start, reach, 0., height, pitch)
    entry = anchor.copy()
    entry[0] -= .105
    stage = entry.copy()
    stage[0] -= .18
    next_button = mode == "press" and plan.ball > 0
    if next_button:
        entry[0] += .026
        entry[1] -= .072
        # Keep the tool near the panel and let the body carry it laterally.
        axes_body = Rotation.from_euler("y", pitch).as_matrix()
        ready = (axes_body.T @ (pre[:3] - (entry[:3] + [0, .072, 0])),
                 axes_body.T @ axes.as_matrix(), True)
        step = entry[:2] - plan.base[:2]
        duration = max(1., abs(step[1]) / .122)
        plan.add("PRE_CONTACT", duration, base=entry, velocity_end=[.04, .103], arm=ready)
    else:
        runway(plan, stage, .15, "NAVIGATE_CONTACT")
        plan.add("PREPARE", .66, base=(plan.base + entry) / 2, speed=.12, arm=bridge,
                 jaws=FINGER_TRAVEL if mode == "pull" else jaws)
        plan.add("PRE_CONTACT", .86, base=entry, speed=.10, arm=world(pre))
    plan.event("precontact")
    contact_base = anchor.copy()
    contact_base[0] -= .025 if mode == "press" else 0.
    contact_speed = {"press": .062, "push": .13, "pull": 0.}[mode]
    plan.add("REACH_CONTACT", .84 if mode == "press" else 1.00, base=contact_base,
             speed=contact_speed, arm=world(tcp_start))
    plan.event("contact")

    revolute = obj.get("joint", {}).get("type") == "revolute"
    if mode == "pull":
        close_time = .38
        close_speed = -.075
        end = plan.base.copy()
        end[0] += .5 * close_time * close_speed
        plan.add("GRASP_HANDLE", close_time, base=end, speed=close_speed, jaws=jaws)
        plan.event("grasp_end")
    plan.event("actuation_start")

    tcp_final = tcp_at(np.ones(1))[0]
    start_base = plan.base.copy()
    end = start_base.copy()
    base_samples = None
    if mode == "press":
        duration, final_speed = .48, .059
        end[0] += .5 * (contact_speed + final_speed) * duration
    elif mode == "push":
        duration, final_speed = 1.72, .125
        end[0] += .22
    elif revolute:
        duration, final_speed = 7.6, 0.
        turn = .60 * obj["joint"]["target"]
        end[4] = turn
        offset = reach + .5 * close_time * abs(close_speed)
        end[:2] = tcp_final[:2] - offset * heading(turn)

        def base_samples(u):
            progress = smootherstep(u)
            yaw = turn * progress
            samples = np.broadcast_to(start_base, (len(u), 5)).copy()
            samples[:, :2] = tcp_at(progress)[:, :2] - offset * np.c_[np.cos(yaw), np.sin(yaw)]
            # Smoothly dissipate the incoming reverse velocity while both tracks enter the arc.
            samples[:, 0] += close_speed * duration * u * (1 - u)**4 * (1 + 4 * u)
            samples[:, 4] = yaw
            return samples
    else:
        duration, final_speed = 1.85, -.12
        end[:2] += .91 * (tcp_final[:2] - tcp_start[:2])

    plan.add({"press": "PRESS", "push": "PUSH", "pull": "PULL"}[mode], duration, base=end,
             speed=final_speed, arm=world(tcp_final), base_samples=base_samples,
             tcp_samples=lambda u, _base, _axes: tcp_values(tcp_at(smootherstep(u))))
    plan.event("actuation_end")
    if mode == "press":
        end = plan.base.copy()
        end[0] += .021
        plan.add("UNPRESS", .40, base=end, speed=.045, arm=world(tcp_start),
                 tcp_samples=lambda u, _base, _axes: tcp_values(tcp_at(1 - smootherstep(u))))
    elif mode == "pull":
        end = plan.base.copy()
        end[:2] -= (.025 if revolute else .04) * heading(end[4])
        plan.add("RELEASE_HANDLE", .37, base=end, speed=-.10 if revolute else -.12, jaws=FINGER_TRAVEL)
    plan.event("release")
    away = tcp_start.copy() if mode == "press" else tcp_final.copy()
    away[:3] -= rotation(away).apply([0, 0, .095])
    if mode == "press":
        # Clear the panel while the body moves toward the next target.
        away[2] += .04
        end = plan.base.copy()
        end[:2] += [.013, .050]
        plan.add("WITHDRAW", .62, base=end, velocity_end=np.array([0., .105]), arm=world(away))
        if following_button:
            plan.event("retract_end")
            return
    else:
        end = plan.base.copy()
        retreat = .11
        if mode == "push":
            away = tcp_final.copy()
            away[:3] += [-.015, 0., .105]
            retreat = .016
        end[:2] -= retreat * heading(end[4])
        plan.add("WITHDRAW", .84, base=end, speed=-.12, arm=world(away))
    end = plan.base.copy()
    if mode == "press":
        end[1] += .12
        next_velocity = np.array([0., .13])
    else:
        end[:2] -= .15 * heading(end[4])
        next_velocity = -.14 * heading(end[4])
    end[2:4] = [plan.stand, 0.]
    plan.add("RETRACT", 1.14, base=end, velocity_end=next_velocity, arm=bridge)
    plan.event("retract_end")
    if mode != "press":
        end = plan.base.copy()
        end[:2] += .68 * next_velocity
        plan.add("CLEAR", .68, base=end, velocity_end=next_velocity, arm=plan.carry)

def tcp_values(samples):
    return samples[:, :3], rotation(samples).as_matrix()


def plan_task(scene, config, arm):
    carry = (*arm.evaluate(HOME_ARM), True)
    bridge = (*arm.evaluate(np.array([0., 1.66, -1.05, -.38, 0., 3.04])), True)
    plan = Timeline(scene, config["motion"], carry, config["navigation"])
    plan.add("START", .08, stop_reason="task_start")
    objects = scene["movable_objects"] + scene["articulated_objects"]
    for i, (obj, goal) in enumerate(zip(objects, scene["task_goals"])):
        plan.ball = i
        if "mode" in obj:
            constraint(plan, arm, bridge, obj, goal, following_button=(
                i + 1 < len(objects) and objects[i + 1].get("mode") == "press"))
        else:
            pick_and_place(plan, arm, bridge, obj, goal)
        obj["contact_point_in_tool"] = (arm.tcp + np.asarray(goal.get("tip_in_tcp", [0, 0, 0]))).tolist()
    plan.ball = -1
    end = plan.base.copy()
    end[:2] += .45 * plan.velocity[:2]
    plan.add("FINISH", .90, base=end, stop_reason="task_finish")
    for event in plan.events:
        index = event.pop("ball_id")
        event["object_id"] = objects[index]["entity_id"] if index >= 0 else ""
    clip = plan.serialize()
    clip["active_object_index"] = clip.pop("active_ball_id")
    phases = clip["task_phase"]
    clip["contact_locked"] = np.isin(phases, ["DESCEND", "GRASP", "LIFT", "PLACE", "RELEASE",
                                             "GRASP_HANDLE", "PRESS", "UNPRESS", "PUSH", "RELEASE_HANDLE"])
    if scene["task_type"] == "drawer_open":
        clip["contact_locked"] |= phases == "PULL"
    return clip, plan.events
