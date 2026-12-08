"""Synthesize object state and independently audit the saved interaction reference."""

from functools import partial

import mujoco as mj
import numpy as np

from tools.ball_collection.analysis import intervals
from tools.ball_collection.quality_check import audit
from tools.ball_collection.synthesis import continuous_quat
from tools.ball_collection.trajectories import angular_velocity, derivative, smootherstep

from . import BOTTLE_TASKS
from .scene import half_extent, interpolate, inverse, joint_pose, moving_entities, rotation, supported_bottom, transform


def event_frames(events):
    groups = {}
    for event in events:
        groups.setdefault(event["object_id"], {})[event["name"]] = event["frame"]
    return groups


def object_trace(clip, events, scene, dt):
    entities = moving_entities(scene)
    initial = np.asarray([obj["pose"] for obj in entities])
    frames, count = len(clip["time"]), len(entities)
    poses = np.broadcast_to(initial, (frames, count, 7)).copy()
    joint = np.zeros((frames, count))
    joint_mask = np.array(["joint" in obj for obj in entities])
    attached = np.zeros((frames, count), dtype=bool)
    payload = np.zeros_like(attached)
    contact = np.full((frames, count), "no_contact", dtype="<U24")
    mode = np.full((frames, count), "supported", dtype="<U16")
    tcp = clip["ee_pose_actual_world"]
    groups = event_frames(events)

    def progress(a, b):
        return smootherstep(np.linspace(0, 1, b - a + 1))

    for i, (obj, goal) in enumerate(zip(entities, scene["task_goals"])):
        marks = groups[obj["entity_id"]]
        release = marks["release"]
        if "mode" not in obj:
            grasp, touchdown = marks["grasp_end"], marks["touchdown"]
            local = transform(inverse(tcp[grasp]), initial[i])
            poses[grasp:touchdown + 1, i] = transform(tcp[grasp:touchdown + 1], local)
            poses[touchdown:, i] = poses[touchdown, i]
            attached[grasp:release, i] = True
            payload[grasp:touchdown, i] = True
            contact[marks["grasp_start"]:release, i] = "grasp_reference"
            mode[grasp:touchdown, i] = "grasped"
            continue

        begin, end = marks["actuation_start"], marks["actuation_end"]
        weight = progress(begin, end)
        start_contact = marks["contact"]
        if "joint" in obj:
            joint[:, i] = obj["joint"]["initial"]
            joint[begin:end + 1, i] += weight * obj["joint"]["target"]
            joint[end + 1:, i] = joint[end, i]
            if obj["mode"] == "press":
                joint[end:release + 1, i] = obj["joint"]["target"] * (1 - progress(end, release))
                joint[release + 1:, i] = obj["joint"]["initial"]
            poses[:, i] = joint_pose(obj, joint[:, i])
            mode[:, i] = "articulated"
        if obj["mode"] == "push":
            poses[begin:end + 1, i] = interpolate(initial[i], np.asarray(goal["pose"]), weight)
            poses[end + 1:, i] = goal["pose"]
            mode[begin:release, i] = "pushed"
            contact[start_contact:release, i] = "push_contact"
            contact[release, i] = "push_released"
        elif obj["mode"] == "press":
            contact[start_contact:release, i] = "button_contact"
            contact[end, i] = "button_pressed"
            contact[release, i] = "button_released"
        else:
            attached[marks["grasp_end"]:release, i] = True
            contact[start_contact:release, i] = "handle_grasp"
            contact[release, i] = "handle_released"
    matrices = rotation(poses.reshape(-1, 7)).as_matrix().reshape(frames, count, 3, 3)
    for i in range(count):
        poses[:, i, 3:] = continuous_quat(matrices[:, i])
    active = clip["active_object_index"]
    ids = np.asarray([obj["entity_id"] for obj in entities])
    sites = np.asarray([obj.get("site_part", "grasp_site") for obj in entities])
    site_poses = np.stack([
        transform(poses[:, i], np.asarray(obj.get("interaction_site", goal.get("grasp_site"))))
        for i, (obj, goal) in enumerate(zip(entities, scene["task_goals"]))
    ], axis=1)
    reference_frame = clip["tcp_reference_frame_mode"]
    reference_frame[np.isin(clip["task_phase"], ["PRESS", "UNPRESS", "PUSH", "PULL"])] = "OBJECT"
    return {
        "object_ids": ids, "active_object_id": np.where(active >= 0, ids[active], ""),
        "active_interaction_site_id": np.where(active >= 0, sites[active], ""),
        "task_type": np.asarray(scene["task_type"]), "object_reference_poses": poses,
        "object_reference_linear_velocities": derivative(poses[..., :3], dt),
        "object_reference_angular_velocities": np.stack([angular_velocity(matrices[:, i], dt) for i in range(count)], axis=1),
        "object_joint_reference_positions": joint, "object_joint_reference_velocities": derivative(joint, dt),
        "object_joint_mask": joint_mask, "object_masses": np.asarray([obj.get("mass", 0.) for obj in entities]),
        "contact_reference": contact, "interaction_mode": mode, "object_attached_reference": attached,
        "object_interaction_site_poses": site_poses,
        "payload_attached_reference": payload, "physics_validated": np.asarray(False),
    }


class InteractionReplay:
    """Restore rigid object poses and narrow contact permissions during independent FK."""

    def __init__(self, clip, scene, events, robot=None):
        self.entities = moving_entities(scene)
        self.track = clip["object_reference_poses"]
        self.joints = clip["object_joint_reference_positions"]
        self.masses = clip["payload_attached_reference"] * clip["object_masses"]
        self.groups = event_frames(events)
        self.mid_frames = set()
        self.windows = []
        self.wrist_frames = {}
        self.wrist_samples = {}
        for obj in self.entities:
            marks = self.groups[obj["entity_id"]]
            first = marks.get("pregrasp", marks.get("precontact"))
            self.mid_frames.update(range(first, marks["retract_end"]))
            first = marks.get("grasp_start", marks.get("contact"))
            self.windows.append((first, marks["release"]))
            if "touchdown" in marks:
                for phase, start, end in (("grasp", "grasp_start", "grasp_end"),
                                          ("place", "touchdown", "release")):
                    label = f"{obj['entity_id']}:{phase}"
                    self.wrist_samples[label] = []
                    for frame in range(marks[start], marks[end] + 1):
                        self.wrist_frames[frame] = label
        self.finger_geoms = set()
        self.robot = robot
        self.clearance = {}
        self.clearance_pairs = {}
        if robot is not None:
            model = robot.model
            self.finger_geoms.update(model.geom(f"{link}_collision_0").name for link in robot.spec.finger_links)
            moving = {f"entity_{obj['entity_id']}" for obj in self.entities}
            scene_geoms = [(i, model.body(int(model.geom_bodyid[i])).name, model.geom(i).name)
                           for i in range(model.ngeom) if model.geom(i).name.startswith("entity_") and model.geom_contype[i]]
            self.scene_pairs = [
                (a, b, "/".join(sorted((name_a, name_b))))
                for index, (a, body_a, name_a) in enumerate(scene_geoms)
                for b, body_b, name_b in scene_geoms[index + 1:]
                if body_a != body_b and (body_a in moving or body_b in moving)
            ]
            self.wrist_bodies = [model.body(link).id for link in robot.spec.arm_links[-2:]]
            self.wrist_geoms = [model.geom(f"{link}_collision_0").id for link in robot.spec.arm_links[-2:]]
            self.wrist_scene_geoms = [model.geom("floor").id, *(i for i, _, _ in scene_geoms)]
            self.wrist_base_geoms = np.flatnonzero((model.geom_bodyid == robot.base) & (model.geom_group == 3))
            if scene["task_type"] in BOTTLE_TASKS:
                collision = np.flatnonzero(model.geom_group == 3)
                tool_bodies = [model.body(link).id for link in
                               (*robot.spec.arm_links[1:], robot.spec.tool_link, *robot.spec.finger_links)]
                wheels_and_knees = [*robot.wheel_bodies, *(model.jnt_bodyid[model.joint(name).id]
                                    for name in robot.spec.leg_joints[2::3])]
                wheel_knee = collision[np.isin(model.geom_bodyid[collision], wheels_and_knees)]
                arm = collision[np.isin(model.geom_bodyid[collision], tool_bodies)]
                for label, first, second in [
                    ("wrist_to_chassis", self.wrist_geoms, self.wrist_base_geoms),
                    *((f"{name}_{kind}", selection, [i for i, body, _ in scene_geoms if body == f"entity_{name}"])
                      for name in ("source_table", "target_table") for kind, selection in
                      (("wheel_knee", wheel_knee), ("arm", arm))),
                ]:
                    pairs = np.array([(a, b) for a in first for b in second], dtype=int)
                    if len(pairs):
                        a, b = pairs.T
                        self.clearance_pairs[label] = (a, b, model.geom_rbound[a] + model.geom_rbound[b])
                        self.clearance[label] = .25


    def sample_clearance(self):
        model, data = self.robot.model, self.robot.data
        for label, (a, b, radii) in self.clearance_pairs.items():
            distance = self.clearance[label]
            near = np.flatnonzero(np.linalg.norm(data.geom_xpos[a] - data.geom_xpos[b], axis=1) - radii < distance)
            for index in near:
                distance = min(distance, mj.mj_geomDistance(model, data, a[index], b[index], distance, None))
            self.clearance[label] = distance

    def sample_wrist(self, frame):
        label = self.wrist_frames.get(frame)
        if label is None:
            return
        model, data = self.robot.model, self.robot.data
        segment = np.diff(data.xpos[self.wrist_bodies], axis=0)[0]
        pitch = np.degrees(np.arctan2(-segment[2], np.linalg.norm(segment[:2])))
        def nearest(geoms):
            return min(mj.mj_geomDistance(model, data, a, int(b), .25, None)
                       for a in self.wrist_geoms for b in geoms)

        self.wrist_samples[label].append((pitch, nearest(self.wrist_base_geoms), nearest(self.wrist_scene_geoms)))

    def wrist_metrics(self):
        result = {}
        for label, samples in self.wrist_samples.items():
            angle, base, scene = np.asarray(samples).T
            result[label] = {"downward_pitch_median_deg": float(np.median(angle)),
                             "min_distance_to_base_m": float(base.min()),
                             "min_distance_to_scene_m": float(scene.min())}
        return result

    def poses(self, frame, fraction=0.):
        values = self.track[frame]
        if fraction:
            values = np.stack([interpolate(start, end, fraction)
                               for start, end in zip(values, self.track[frame + 1])])
        if any("joint" in obj for obj in self.entities):
            values = values.copy()
            for i, obj in enumerate(self.entities):
                if "joint" in obj:
                    next_frame = frame + int(bool(fraction))
                    q = (1 - fraction) * self.joints[frame, i] + fraction * self.joints[next_frame, i]
                    values[i] = joint_pose(obj, q)
        return values

    def allowed(self, frame, fraction):
        return partial(self._allowed, frame + fraction)

    def scene_contacts(self):
        """MuJoCo's collision dispatcher omits static–mocap geometry pairs."""
        model, data = self.robot.model, self.robot.data
        failures = []
        for a, b, name in self.scene_pairs:
            if np.linalg.norm(data.geom_xpos[a] - data.geom_xpos[b]) > model.geom_rbound[a] + model.geom_rbound[b]:
                continue
            distance = mj.mj_geomDistance(model, data, a, b, .001, None)
            if distance < -.0007:
                failures.append((name, float(distance)))
        return failures

    def _allowed(self, frame, link_a, name_a, link_b, name_b, contact):
        if contact.dist < -.0015:
            return False
        if name_b in self.finger_geoms:
            name_a, name_b = name_b, name_a
        if name_a not in self.finger_geoms:
            return False
        for obj, (first, last) in zip(self.entities, self.windows):
            if not first <= frame <= last:
                continue
            if name_b != f"entity_{obj['entity_id']}:{obj.get('site_part', 'object')}":
                continue
            # Contact points must be in the calibrated pad section for a
            # grasp, or at the forward fingertip surface for pushing/pressing.
            data = self.robot.data
            tool_axes = data.xmat[self.robot.tool].reshape(3, 3)
            local = tool_axes.T @ (contact.pos - data.xpos[self.robot.tool])
            reference = obj["contact_point_in_tool"]
            tolerance = .018 if obj.get("mode") in ("press", "push") else .038
            # The ordinary Piper opens along tool Y; Piper-X opens along X.
            pad_axes = [1, 2] if self.robot.spec.m1 else [0, 2]
            return np.linalg.norm((local - reference)[pad_axes]) < tolerance
        return False


def interaction_metrics(clip, events, dt):
    velocity = clip["base_lin_vel"]
    speed = np.linalg.norm(velocity[:, :2], axis=1)
    moving = speed >= .03
    rotating = abs(clip["base_ang_vel"][:, 2]) >= .04
    arm = np.linalg.norm(clip["arm_qd"], axis=1) >= .10
    stationary = (speed < .01) & (abs(clip["base_ang_vel"][:, 2]) < .02)
    stops = []
    for start, end in intervals(stationary):
        duration = (end - start - int(end == len(speed))) * dt
        if duration >= .2 - 1e-9:
            middle = (start + end - 1) // 2
            reason = clip["base_stop_reason"][middle] or "navigation_or_idle"
            if start == 0 or end == len(speed):
                reason = "task_start" if start == 0 else "task_finish"
            stops.append(dict(start_s=start * dt, end_s=start * dt + duration, duration_s=duration,
                              phase=str(clip["task_phase"][middle]), reason=str(reason)))
    return dict(episode_duration_s=float(clip["time"][-1]),
                base_path_length_m=float(np.linalg.norm(np.diff(clip["base_pos"][:, :2], axis=0), axis=1).sum()),
                base_translation_time_s=float(moving[:-1].sum() * dt),
                base_rotation_time_s=float(rotating[:-1].sum() * dt),
                base_in_place_rotation_time_s=float((rotating & ~moving)[:-1].sum() * dt),
                base_stationary_time_s=float(stationary[:-1].sum() * dt),
                arm_motion_time_s=float(arm[:-1].sum() * dt),
                base_arm_overlap_time_s=float(((moving | rotating) & arm)[:-1].sum() * dt),
                base_arm_overlap_ratio=float(((moving | rotating) & arm)[:-1].sum() / max(1, arm[:-1].sum())),
                base_acceleration_peak_m_s2=float(np.linalg.norm(clip["base_lin_acc"], axis=1).max()),
                base_jerk_peak_m_s3=float(np.linalg.norm(derivative(clip["base_lin_acc"], dt), axis=1).max()),
                body_height_range_m=[float(clip["base_pos"][:, 2].min()), float(clip["base_pos"][:, 2].max())],
                body_pitch_range_rad=[float(clip["base_rpy"][:, 1].min()), float(clip["base_rpy"][:, 1].max())],
                body_roll_range_rad=[float(clip["base_rpy"][:, 0].min()), float(clip["base_rpy"][:, 0].max())],
                interaction_base_speeds=[dict(event=e["name"], object_id=e["object_id"], speed_m_s=float(speed[e["frame"]]))
                                         for e in events if e["name"] in ("grasp_start", "contact", "release")],
                unclassified_stop_count=sum(s["reason"] == "navigation_or_idle" for s in stops),
                stops=stops)


def task_audit(clip, scene, events, dt):
    issues, stats = [], {}
    groups = event_frames(events)
    if any(not 0 <= e["frame"] < len(clip["time"]) or
           abs(clip["time"][e["frame"]] - e["time_s"]) > 1e-8 for e in events):
        issues.append("event_time_alignment")
    if any(a["frame"] > b["frame"] for a, b in zip(events, events[1:])):
        issues.append("event_order")
    if sum(map(len, groups.values())) != len(events):
        issues.append("duplicate_task_event")
    tcp = clip["ee_pose_actual_world"]
    for i, (obj, goal) in enumerate(zip(moving_entities(scene), scene["task_goals"])):
        name = obj["entity_id"]
        marks, trajectory = groups[name], clip["object_reference_poses"][:, i]
        angular = clip["object_reference_angular_velocities"][:, i]
        v = clip["object_reference_linear_velocities"][:, i]
        if np.any(np.sum(trajectory[1:, 3:] * trajectory[:-1, 3:], axis=1) <= 0):
            issues.append(f"{name}:quaternion_sign")
        if not np.allclose(np.linalg.norm(trajectory[:, 3:], axis=1), 1., atol=1e-6):
            issues.append(f"{name}:quaternion_norm")
        if np.max(np.linalg.norm(np.diff(trajectory[:, :3], axis=0), axis=-1)) > .025:
            issues.append(f"{name}:object_step")
        if "joint" in obj:
            q = clip["object_joint_reference_positions"][:, i]
            lo, hi = obj["joint"]["limits"]
            peak = q[marks["actuation_end"]]
            final = obj["joint"]["initial"] if goal["return_to_rest"] else goal["joint_position"]
            fk = joint_pose(obj, q)
            error = max(abs(final - q[-1]), abs(goal["joint_position"] - peak))
            stats[name] = dict(joint_goal_error=float(error), joint_target=goal["joint_position"],
                               joint_actual_peak=float(peak), joint_final=float(q[-1]))
            same_orientation = np.allclose(abs(np.sum(fk[:, 3:] * trajectory[:, 3:], axis=1)), 1., atol=1e-8)
            if (q.min() < lo - 1e-8 or q.max() > hi + 1e-8 or error > 1e-8 or not same_orientation
                    or not np.allclose(fk[:, :3], trajectory[:, :3], atol=1e-8)):
                issues.append(f"{name}:joint_constraint")
        else:
            primitive = obj["parts"][0]
            bottom = np.full(len(trajectory), np.inf)
            for part in obj["parts"]:
                part_pose = transform(trajectory, np.asarray(part["pose"]))
                bottom = np.minimum(bottom, part_pose[:, 2] - half_extent(part["geometry"], part["size"], part_pose))
            target = np.asarray(goal["pose"])
            error = np.linalg.norm(trajectory[-1, :3] - target[:3])
            tilt = (rotation(trajectory[-1]) * rotation(target).inv()).magnitude()
            if primitive["geometry"] == "sphere":
                tilt = 0.
            if primitive["geometry"] == "cylinder":
                a, b = rotation(trajectory[-1]).apply([0, 0, 1]), rotation(target).apply([0, 0, 1])
                tilt = np.arccos(np.clip(a @ b, -1, 1))
            support = abs(bottom[-1] - goal["support_height"])
            stats[name] = dict(goal_position_error_m=float(error), goal_orientation_error_rad=float(tilt),
                               support_height_error_m=float(support))
            if error > .001 or tilt > .012 or support > .001 or bottom.min() < -.001:
                issues.append(f"{name}:placement_or_support")
        if "mode" in obj:
            first = marks.get("grasp_end", marks["contact"])
            last = marks["release"]
            site = transform(trajectory[first:last + 1], np.asarray(obj["interaction_site"]))
            wanted = transform(site, np.asarray(goal["site_tcp"]))
            delta = tcp[first:last + 1, :3] - wanted[:, :3]
            angle = (rotation(tcp[first:last + 1]) * rotation(wanted).inv()).magnitude()
            error = np.linalg.norm(delta, axis=1).max()
            stats[name].update(contact_constraint_max_m=float(error), contact_constraint_max_rad=float(angle.max()),
                               contact_constraint_relative_speed_m_s=float(np.linalg.norm(derivative(delta, dt), axis=1).max()))
            if error > 2e-5 or angle.max() > 1e-4:
                issues.append(f"{name}:contact_constraint")
            if obj["mode"] == "push" and (abs(bottom).max() > .001 or
                                          np.any(np.diff(trajectory[:, 0]) < -1e-8)):
                issues.append(f"{name}:push_support_or_direction")
        else:
            grasp, touchdown, release = (marks[key] for key in ("grasp_end", "touchdown", "release"))
            before = slice(marks["grasp_start"] + 1, grasp)
            expected = transform(np.asarray(obj["pose"]), np.asarray(goal.get("control_grasp_site", goal["grasp_site"])))
            relation = transform(inverse(tcp[grasp:touchdown + 1]), trajectory[grasp:touchdown + 1])
            drift = np.linalg.norm(relation[:, :3] - relation[0, :3], axis=1).max()
            drift_angle = (rotation(relation) * rotation(relation[0]).inv()).magnitude().max()
            grasp_error = np.linalg.norm(expected[:3] - tcp[grasp, :3])
            grasp_speed = np.linalg.norm(clip["ee_velocity_world"][before, :3], axis=1).max()
            lift = bottom[marks["lift_end"]] - obj["support_height"]
            exit_dist = np.linalg.norm(tcp[marks["retract_end"], :3] - tcp[release, :3])
            release_speed = np.linalg.norm(v[touchdown])
            release_angular = np.linalg.norm(angular[touchdown])
            jaw_error = np.max(abs(clip["gripper_q"][grasp] - goal["hold_slide_m"]))
            stats[name].update(attachment_transform_drift_m=float(drift),
                               attachment_transform_drift_rad=float(drift_angle), grasp_error_m=float(grasp_error),
                               grasp_relative_speed_m_s=float(grasp_speed), lift_clearance_m=float(lift),
                               release_speed_m_s=float(release_speed), jaw_slide_error_m=float(jaw_error),
                               release_angular_speed_rad_s=float(release_angular), exit_clearance_m=float(exit_dist))
            if goal["reorient"]:
                initial_axis, final_axis = rotation(trajectory[[0, -1]]).apply([0, 0, 1])
                stats[name]["axis_reorientation_rad"] = float(np.arccos(np.clip(initial_axis @ final_axis, -1, 1)))
            if (drift > 1e-8 or drift_angle > 1e-8 or grasp_error > .001 or grasp_speed > .005 or lift < .04 or exit_dist < .055
                    or release_speed > .012 or release_angular > .035 or jaw_error > 1e-6):
                issues.append(f"{name}:grasp_lift_or_release")
    if np.any(clip["object_attached_reference"].sum(axis=1) > 1):
        issues.append("overlapping_attachments")
    return stats, issues


def bottle_metrics(clip, scene, events, arm, dt):
    obj = scene["movable_objects"][0]
    marks = event_frames(events)[obj["entity_id"]]
    g, carry, forward, touch, release = (marks[key] for key in
                                        ("grasp_end", "carry_ready", "transport_start", "touchdown", "release"))
    trajectory = clip["object_reference_poses"][:, 0]
    tilt = np.degrees(np.arccos(np.clip(rotation(trajectory).as_matrix()[:, 2, 2], -1, 1)))
    speed = np.linalg.norm(clip["object_reference_linear_velocities"][:, 0], axis=1)
    axes = rotation(clip["grasp_center_pose_actual_world"])
    tcp = clip["grasp_center_pose_actual_world"][:, :3]
    build = clip["base_rpy"][:, 2]
    forward_world = np.c_[np.cos(build), np.sin(build)]
    side_world = np.c_[-np.sin(build), np.cos(build)]
    loaded = slice(carry, touch + 1)
    travel = slice(forward, touch + 1)

    robot = arm.robot
    robot.set_pose(np.r_[clip["base_pos"][g], clip["base_quat"][g]], clip["leg_q"][g],
                   clip["wheel_q"][g], clip["arm_q"][g], clip["gripper_q"][g], objects=trajectory[g:g + 1])
    expected = transform(trajectory[g], np.asarray(scene["task_goals"][0]["grasp_site"]))[:3]
    pad_center = arm.measured_pad_center(robot.data)
    tool_local = axes[g].inv().apply(expected - robot.data.xpos[robot.tool])
    _, distances = arm.jaw_contacts(clip["gripper_q"][g], tool_local)
    radius = obj["parts"][0]["size"][0]
    gaps = np.asarray(distances) - radius
    carry_speed = float(speed[g:touch + 1].max())

    def planar_metrics(position):
        velocity = derivative(position[:, :2], dt)
        vx, vy = (np.sum(velocity * axis, axis=1) for axis in (forward_world, side_world))
        return dict(
            post_grasp_forward_m=float((position[carry, :2] - position[g, :2]) @ forward_world[g]),
            loaded_xy_m=float(np.linalg.norm(np.diff(position[loaded, :2], axis=0), axis=1).sum()),
            reverse_m=float(np.maximum(-vx[loaded][:-1] - 1e-8, 0).sum() * dt),
            lateral_m=float(np.maximum(np.abs(vy[loaded][:-1]) - 1e-8, 0).sum() * dt),
            transport_stops=sum(1 for a, b in intervals(np.linalg.norm(velocity[travel], axis=1) < .01)
                                if (b - a) * dt > .10 and a > 0 and b < len(vx[travel])),
        )

    angles = np.abs(clip["base_ang_vel"][loaded, 2])
    base_axes = rotation(np.c_[clip["base_pos"], clip["base_quat"]])
    x = base_axes.inv().apply(tcp - clip["base_pos"])[:, 0]
    vx = derivative(x, dt)
    ax = derivative(vx, dt)
    joint_speed = np.linalg.norm(clip["arm_qd"], axis=1)

    def coordination(start, end):
        section = slice(start, end + 1)
        tail = slice(max(start, end - round(1. / dt)), end + 1)
        internal_stops = sum((b - a) * dt for a, b in intervals(joint_speed[section] < .05)
                             if a > 0 and b < end - start + 1 and (b - a) * dt > .10)
        return dict(internal_stop_s=float(internal_stops), max_forward_tcp_m=float(x[section].max()),
                    extra_forward_tcp_m=float(x[section].max() - max(x[start], x[end])),
                    peak_forward_speed_m_s=float(np.maximum(vx[section], 0).max()),
                    last_second_forward_speed_m_s=float(np.maximum(vx[tail], 0).max()),
                    peak_forward_acceleration_m_s2=float(abs(ax[section]).max()),
                    last_second_forward_acceleration_m_s2=float(abs(ax[tail]).max()))

    metrics = dict(
        pad_center_error_m=float(np.linalg.norm(expected - pad_center)), pad_surface_gaps_m=gaps.tolist(),
        grasp_center_world_speed_m_s=float(np.linalg.norm(clip["grasp_center_velocity_world"][g, :3])),
        touchdown_center_world_speed_m_s=float(np.linalg.norm(clip["grasp_center_velocity_world"][touch, :3])),
        release_center_world_speed_m_s=float(np.linalg.norm(clip["grasp_center_velocity_world"][release, :3])),
        bottle_loaded_peak_tilt_deg=float(tilt[(carry if "reorient_start" in marks else g):touch + 1].max()),
        bottle_transport_peak_tilt_deg=float(tilt[carry:marks["place_approach_start"] + 1].max()),
        bottle_loaded_peak_speed_m_s=carry_speed, bottle_final_tilt_deg=float(tilt[-1]),
        arm_speed_p95_rad_s=dict(zip(robot.spec.arm_joints, np.percentile(abs(clip["arm_qd"]), 95, axis=0).tolist())),
        loaded_turns=sum(1 for a, b in intervals(angles > .02) if (b - a) * dt > .10),
        loaded_yaw_change_deg=float(np.degrees(np.sum(abs(np.diff(build[loaded]))))),
        actual_base=planar_metrics(clip["base_pos"]), nominal_base=planar_metrics(clip["base_nominal_pos"]),
        approach=coordination(marks["pregrasp"], marks["grasp_start"]),
        placement=coordination(marks["place_approach_start"], touch),
    )
    issues = []
    tabletop = {}
    for furniture in scene["static_entities"]:
        name = furniture["entity_id"]
        top = furniture["parts"][0]
        tabletop_pose = transform(np.asarray(furniture["pose"]), np.asarray(top["pose"]))
        local = transform(inverse(tabletop_pose), trajectory)[:, :3]
        half = np.asarray(top["size"][:2])
        frame = 0 if name == "source_table" else release
        edge_margin = float(np.min(half - abs(local[frame, :2])) - radius)
        tabletop[name] = dict(footprint_edge_margin_m=edge_margin)
        if edge_margin <= 0:
            issues.append(f"bottle:{name}_footprint")
        if name == "target_table":
            offset = np.maximum(abs(local[forward:touch, :2]) - half, 0)
            crossings = np.flatnonzero(np.linalg.norm(offset, axis=1) <= radius)
            if len(crossings):
                first = forward + crossings[0]
                body = obj["parts"][0]
                body_pose = transform(trajectory[first], np.asarray(body["pose"]))
                bottom = body_pose[2] - half_extent(body["geometry"], body["size"], body_pose)
                tabletop[name]["bottle_bottom_clearance_at_entry_m"] = float(bottom - furniture["support_surface"])
    metrics["tabletop"] = tabletop
    bottom = supported_bottom(trajectory, obj["parts"])
    metrics["initial_bottle_tilt_deg"] = float(tilt[0])
    metrics["initial_support_error_m"] = float(abs(bottom[0] - obj["support_height"]))
    if metrics["initial_support_error_m"] > .001:
        issues.append("bottle:initial_support")
    if "reorient_start" in marks:
        first, last = marks["reorient_start"], marks["reorient_end"]
        if not g < marks["lift_end"] <= first < last <= carry:
            issues.append("bottle:reorientation_event_order")
        mid = interpolate(trajectory[first:last], trajectory[first + 1:last + 1], .5)
        floor_clearance = min(bottom[first:last + 1].min(), supported_bottom(mid, obj["parts"]).min())
        axis = rotation(trajectory[[first, last]]).as_matrix()[:, :, 2]
        angle = np.degrees(np.arccos(np.clip(axis[0] @ axis[1], -1, 1)))
        metrics.update(reorientation_angle_deg=float(angle), reorientation_duration_s=(last - first) * dt,
                       min_bottle_floor_clearance_during_reorientation_m=float(floor_clearance),
                       reorientation_attachment_drift_m=float(np.linalg.norm(
                           np.diff(transform(inverse(clip["ee_pose_actual_world"][first:last + 1]),
                                             trajectory[first:last + 1])[:, :3], axis=0), axis=1).max()))
        if (abs(tilt[0] - 90) > .5 or np.max(abs(tilt[g:first + 1] - tilt[0])) > 1.
                or tilt[last] > 1. or floor_clearance < .04 or not 89. <= angle <= 91.):
            issues.append("bottle:lift_or_reorientation")
    if metrics["pad_center_error_m"] > .001 or np.max(np.abs(gaps)) > .001:
        issues.append("bottle:pad_contact_alignment")
    if metrics["bottle_loaded_peak_tilt_deg"] > 5. or metrics["bottle_final_tilt_deg"] > .5:
        issues.append("bottle:upright_carry_or_placement")
    return metrics, issues


def audit_saved(clip, scene, events, arm, dt):
    count = len(moving_entities(scene))
    frames = len(clip["time"])
    shapes = {"object_reference_poses": (frames, count, 7), "object_joint_mask": (count,),
              "object_ids": (count,), "object_masses": (count,), "task_phase": (frames,),
              "object_reference_linear_velocities": (frames, count, 3),
              "object_reference_angular_velocities": (frames, count, 3),
              "object_interaction_site_poses": (frames, count, 7),
              "object_joint_reference_positions": (frames, count),
              "object_joint_reference_velocities": (frames, count),
              "contact_reference": (frames, count), "interaction_mode": (frames, count),
              "object_attached_reference": (frames, count), "payload_attached_reference": (frames, count),
              "active_object_id": (frames,), "active_interaction_site_id": (frames,)}
    for name, shape in shapes.items():
        if name not in clip or clip[name].shape != shape:
            raise ValueError(f"Missing or invalid saved channel {name}, expected shape {shape}")
    if frames < 3 or any(not np.isfinite(data).all() for data in clip.values() if data.dtype.kind in "fciu"):
        raise ValueError("Saved reference needs at least three frames and finite numeric channels")
    if clip["object_ids"].tolist() != [obj["entity_id"] for obj in moving_entities(scene)]:
        raise ValueError("Object IDs differ between the scene and saved reference")
    robot = arm.robot
    replay = InteractionReplay(clip, scene, events, robot)
    # Common ball audit uses an inactive fallback for non-ball scene entities.
    audit_clip = {**clip, "active_ball_id": clip["active_object_index"]}
    common, _ = audit(robot, arm, audit_clip, scene, events, dt, interaction=replay)
    task, issues = task_audit(clip, scene, events, dt)
    metrics = interaction_metrics(clip, events, dt)
    bottle = {}
    if scene["task_type"] in BOTTLE_TASKS:
        bottle, bottle_issues = bottle_metrics(clip, scene, events, arm, dt)
        bottle["clearances_m"] = {**replay.clearance, "finger_to_ground": common["finger_ground_clearance_m"]}
        bottle["min_clearance_m"] = min(bottle["clearances_m"].values())
        issues.extend(bottle_issues)
    passed = common["geometric_checks_passed"] and not issues
    return {**common, **metrics, **({"bottle_transfer": bottle} if bottle else {}),
            "objects": task, "task_errors": issues,
            "link5_to_link6": replay.wrist_metrics(),
            "collision_scope": ("Robot self and environment contacts and moving scene pairs at every frame "
                                "and interaction midframes, with analytic ground support for movable objects"),
            "common_geometry_passed": common["geometric_checks_passed"],
            "geometric_checks_passed": passed, "kinematic_validation_status": "passed" if passed else "failed",
            "task_success_reference": passed, "dynamics_validation_status": "not_run", "physics_validated": False}
