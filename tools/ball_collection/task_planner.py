"""Deterministic routes and an event-aligned reference on a single timeline."""

from copy import copy

import numpy as np
from scipy.spatial.transform import Rotation

from .base_trajectory import speed_profile
from .grasp import grasp_base_position, grasp_rotation
from .navigation import connection, forward_runway, heading, moving_turn
from .scene import FINGER_TRAVEL
from .trajectories import derivative, quintic_hermite, smootherstep, unwrap_near


def arm_samples(u, pose, rotation, first, last, *, world_handoff=None, approach_standoff=0., handoff_anchor=None):
    def world(reference):
        position, axes, local = reference
        if local:
            return pose + np.einsum("nij,j->ni", rotation, position), rotation @ axes
        return np.broadcast_to(position, pose.shape), np.broadcast_to(axes, rotation.shape)

    blend = smootherstep(u)
    point_a, axes_a = world(first)
    point_b, axes_b = world(last)
    last_weight = last[2]
    if world_handoff is not None:
        # Start by reaching toward the terminal target in the body frame,
        # while the fixed world target may still be outside the arm workspace.
        if handoff_anchor is None:
            to_local = rotation[-1].T
            anchor = to_local @ (last[0] - pose[-1]) - [approach_standoff, 0., 0.]
            anchored_point = pose + rotation @ anchor
            anchored_axes = rotation @ (to_local @ last[1])
        else:
            anchored_point, anchored_axes = world(handoff_anchor)
        world_weight = smootherstep((u - world_handoff) / (1 - world_handoff))
        point_b = anchored_point + world_weight[:, None] * (point_b - anchored_point)
        world_delta = Rotation.from_matrix(axes_b @ anchored_axes.swapaxes(-1, -2)).as_rotvec()
        axes_b = Rotation.from_rotvec(world_weight[:, None] * world_delta).as_matrix() @ anchored_axes
        last_weight = 1 - world_weight
    ee = (1 - blend[:, None]) * point_a + blend[:, None] * point_b
    # Relative log is evaluated per sample when switching reference frames.
    delta = Rotation.from_matrix(axes_b @ axes_a.swapaxes(-1, -2)).as_rotvec()
    axes = Rotation.from_rotvec(blend[:, None] * delta).as_matrix() @ axes_a
    weight = (1 - blend) * first[2] + blend * last_weight
    return ee, axes, weight, blend if not first[2] and last[2] else np.zeros_like(blend)


def reference_frame_mode(weight):
    return np.where(weight <= 1e-10, "WORLD", np.where(weight >= 1 - 1e-10, "BODY", "BLEND"))


def deployment_pose(base_at_goal, goal_position, goal_rotation, lift_height, forward_margin):
    """Use the final reach and wrist orientation with a raised body-frame target."""
    base_rotation = Rotation.from_euler("ZYX", [base_at_goal[4], base_at_goal[3], 0.]).as_matrix()
    position = base_rotation.T @ (goal_position - base_at_goal[:3])
    position += [forward_margin, 0., lift_height / base_rotation[2, 2]]
    return position, base_rotation.T @ goal_rotation, True


class Timeline:
    def __init__(self, scene, config, carry, navigation=None, *, finger_travel=FINGER_TRAVEL):
        self.dt = config["dt"]
        self.config = config
        self.basket = np.asarray(scene.get("basket_pose", ())[:2])
        self.ball_positions = np.array([ball["position"] for ball in scene.get("balls", ())])
        self.floor = scene["floor_height"]
        self.stand = scene["robot_initial_pose"][2]
        self.base = np.array([*scene["robot_initial_pose"][:3], 0., scene.get("initial_yaw", 0.)])
        self.velocity = np.zeros(5)
        self.carry = carry
        self.arm = carry
        self.jaws = finger_travel
        self.events = []
        self.segments = []
        self.arm_windows = []
        self.arm_approaches = []
        self.frame = 0
        self.ball = -1
        self.order = []
        self.continuous = config.get("timeline") == "continuous"
        self.boundary_approach = self.continuous and config.get("arm_approach") == "boundary_constrained"
        self.navigation = navigation or {}
        self.navigate_continuously = self.continuous and self.navigation.get("mode", "v2") != "v2"
        self.forward_transport = self.navigation.get("loaded_transport") == "turn_then_forward"
        self.aligned_approach = self.navigation.get("mode") == "aligned_segments"
        self.stop_reason_dtype = "<U20" if "balls" in scene else "<U32"

    def add(self, phase, seconds, *, base=None, speed=None, arm=None, jaws=None,
            path=None, stop_reason="", wrist_position=None, navigation_samples=None,
            tcp_samples=None, base_samples=None, velocity_end=None):
        target_base = self.base if base is None else np.asarray(base)
        target_arm = self.arm if arm is None else arm
        target_jaws = self.jaws if jaws is None else jaws
        target_velocity = np.zeros(5)
        if speed is not None:
            target_velocity[:2] = speed * np.array([np.cos(target_base[4]), np.sin(target_base[4])])
        if velocity_end is not None:
            target_velocity[:2] = velocity_end
        if path is None:
            intervals = max(1, round(seconds / self.dt))
        else:
            distance = np.linalg.norm(target_base[:2] - self.base[:2])
            direction = (target_base[:2] - self.base[:2]) / distance
            motion, path_velocity, _ = speed_profile(
                distance, max(0., self.velocity[:2] @ direction), max(0., target_velocity[:2] @ direction),
                path, self.config["travel_acceleration"], self.config["travel_jerk"], self.dt)
            intervals = len(motion) - 1
        if navigation_samples is not None:
            intervals = len(navigation_samples) - 1
        time = np.linspace(0, 1, intervals + 1)
        duration = intervals * self.dt
        pose = quintic_hermite(self.base, target_base, self.velocity, target_velocity, 0, 0, duration, time)
        velocity = quintic_hermite(self.base, target_base, self.velocity, target_velocity, 0, 0, duration, time, 1)
        if path is not None:
            pose[:, :2] = self.base[:2] + motion[:, None] * direction
            velocity[:, :2] = path_velocity[:, None] * direction
        if navigation_samples is not None:
            pose[:, [0, 1, 4]] = navigation_samples
            velocity[:, :2] = derivative(navigation_samples[:, :2], self.dt)
            velocity[0, :2], velocity[-1, :2] = self.velocity[:2], target_velocity[:2]
        if base_samples is not None:
            pose = base_samples(time)
            velocity = derivative(pose, self.dt)
        rotation = Rotation.from_euler("ZYX", np.c_[pose[:, 4], pose[:, 3], pose[:, 3] * 0]).as_matrix()
        blend = smootherstep(time)
        ee, ee_rotation, body_weight, world_to_body = arm_samples(time, pose[:, :3], rotation, self.arm, target_arm)
        if wrist_position is not None:
            ee = wrist_position(time, duration, pose, rotation)
        if tcp_samples is not None:
            ee, ee_rotation = tcp_samples(time, pose, rotation)
            body_weight = np.zeros_like(blend)
        start = 1 if self.segments else 0
        segment = {
            "base_pos": pose[:, :3], "base_lin_vel": velocity[:, :3],
            "base_rpy": np.c_[pose[:, 3] * 0, pose[:, 3], pose[:, 4]],
            "base_rotation": rotation, "ee_position": ee, "ee_rotation": ee_rotation,
            "gripper_q": np.repeat((self.jaws + (target_jaws - self.jaws) * blend)[:, None], 2, axis=1),
            "active_ball_id": np.full(len(time), self.ball, dtype=np.int16),
            "task_phase": np.full(len(time), phase, dtype="<U20"),
            "base_stop_reason": np.full(len(time), stop_reason, dtype=self.stop_reason_dtype),
            "tcp_body_weight": body_weight,
            "world_to_body_blend": world_to_body,
            "tcp_reference_frame_mode": reference_frame_mode(body_weight),
        }
        self.segments.append({name: value[start:] for name, value in segment.items()})
        self.frame += intervals
        self.base = target_base.copy()
        self.velocity = target_velocity
        self.arm = target_arm
        self.jaws = target_jaws

    def event(self, name, *, frame=None):
        frame = self.frame if frame is None else frame
        self.events.append({"name": name, "ball_id": self.ball,
                            "frame": frame, "time_s": frame * self.dt})

    def schedule_arm(self, phase, start, end, first, last, *, wrist_position=None,
                     world_handoff=None, approach_standoff=0., handoff_anchor=None):
        """Assign an arm transition to existing chassis samples."""
        options = {"world_handoff": world_handoff, "approach_standoff": approach_standoff,
                   "handoff_anchor": handoff_anchor}
        self.arm_windows.append((phase, start, end, first, last, wrist_position, options))

    def schedule_approach(self, start, end, carry, goal, *, edge_lift_m=0.):
        """Defer the direct approach until synthesis has the actual base pose."""
        self.arm_approaches.append((start, end, carry[:2], goal[:2], edge_lift_m))

    def speed_transition_time(self, speed_change, minimum):
        """Duration of a frame-aligned quintic with mean-speed distance."""
        # The resulting cubic velocity has peak acceleration 1.5 dv/T
        # and peak jerk 6 dv/T².
        duration = max(minimum, 1.5 * speed_change / self.config["travel_acceleration"],
                       np.sqrt(6 * speed_change / self.config["travel_jerk"]))
        return int(np.ceil(duration / self.dt - 1e-10)) * self.dt

    def turn(self, yaw, phase):
        yaw = unwrap_near(yaw, self.base[4])
        delta = abs(yaw - self.base[4])
        if delta < 1e-6:
            return
        target = self.base.copy()
        target[4] = yaw
        self.add(phase, max(.65, 1.875 * delta / self.config["turn_rate"]), base=target,
                 stop_reason="pivot" if self.navigate_continuously else "direction_reversal" if self.continuous else "")

    def move(self, point, phase, *, heading=None, lateral=False):
        delta = np.asarray(point) - self.base[:2]
        distance = np.linalg.norm(delta)
        if distance < 1e-6:
            return
        heading = np.arctan2(delta[1], delta[0]) if heading is None else heading
        self.turn(heading, phase)
        target = self.base.copy()
        target[:2] = point
        speed = .085 if lateral else self.config["travel_speed"]
        if self.continuous:
            self.add(phase, 0., base=target, path=speed, stop_reason="safety_stop")
        else:
            self.add(phase, max(.7, 1.875 * distance / speed), base=target)

    def travel(self, point, phase, following_heading):
        delta = np.asarray(point) - self.base[:2]
        if np.linalg.norm(delta) < 1e-6:
            return
        forward = np.arctan2(delta[1], delta[0])
        current = self.base[4]

        def cost(heading):
            entry = abs(unwrap_near(heading, current) - current)
            exit_turn = abs(unwrap_near(following_heading, heading) - heading)
            return entry + exit_turn + (.26 if heading != forward else 0.)

        self.move(point, phase, heading=min((forward, forward + np.pi), key=cost))

    def route(self, point, obstacles, phase, following_heading):
        waypoints = route_waypoints(self.base[:2], point, obstacles)
        if len(waypoints) > 1:
            following = point - waypoints[0]
            self.travel(waypoints[0], phase, np.arctan2(following[1], following[0]))
        self.travel(point, phase, following_heading)

    def transport_forward(self, point, yaw, terminal_speed):
        """Turn once, then follow the placement axis to a moving entry."""
        self.turn(yaw, "ALIGN")
        start = self.frame
        self.event("basket_turn_end")
        target = self.base.copy()
        target[:2] = point
        self.add("TRANSPORT", 0., base=target, speed=terminal_speed, path=self.config["travel_speed"])
        return start

    def connect(self, point, obstacles, phase, exit_yaw, terminal_speed):
        """Join a task runway. Brake or pivot only when a moving join loses clearance."""
        if self.aligned_approach:
            return self.connect_aligned(point, obstacles, phase, exit_yaw, terminal_speed)
        point = np.asarray(point)
        start = self.base[:2]
        entry_yaw = self.base[4]
        initial_speed = self.velocity[:2] @ heading(entry_yaw)
        delta = point - start
        bearing = np.arctan2(delta[1], delta[0])
        candidates = []
        modes = [self.navigation["mode"]]
        fallback = self.navigation.get("fallback_mode", "continuous_path")
        if fallback not in modes:
            modes.append(fallback)
        for mode in modes:
            if mode not in ("combined_motion", "continuous_path"):
                raise ValueError(f"Unknown navigation mode: {mode}")
            navigation = {**self.navigation, "mode": mode}
            for direction in (1., -1.):
                chord_yaw = unwrap_near(bearing + (np.pi if direction < 0 else 0.), entry_yaw)
                for begin in (entry_yaw, chord_yaw):
                    pivot_start = abs(begin - entry_yaw) > 1e-6
                    brake = abs(initial_speed) > 1e-6 and (pivot_start or direction * initial_speed < 0)
                    brake_time = .80 if brake else 0.
                    origin = start + heading(entry_yaw) * (.5 * initial_speed * brake_time)
                    if not clear_segment(start, origin, obstacles):
                        continue
                    for finish in (exit_yaw, chord_yaw):
                        pivot_end = abs(unwrap_near(exit_yaw, finish) - finish) > 1e-6
                        if not pivot_end and direction * terminal_speed < 0:
                            continue
                        samples = connection(origin, point, begin, finish, 0. if brake else initial_speed,
                                             0. if pivot_end else terminal_speed, obstacles,
                                             self.config, navigation, direction)
                        if samples is None:
                            continue
                        end_turn = abs(unwrap_near(exit_yaw, samples[-1, 2]) - samples[-1, 2])
                        score = len(samples) * self.dt + brake_time + 1.875 * (
                            abs(begin - entry_yaw) + end_turn) / self.config["turn_rate"]
                        # A slightly longer continuous connection is preferable to a second pivot.
                        score += .7 * (pivot_start + pivot_end)
                        candidates.append((score, samples, origin, brake_time, begin, pivot_end, mode, 0.))
            if mode == "combined_motion":
                starts = [(0., initial_speed)]
                if abs(initial_speed) > 1e-6:
                    starts += [(.80, 0.), (.92, -np.sign(initial_speed) * .085)]
                for brake_time, departure_speed in starts:
                    origin = start + .5 * brake_time * (initial_speed + departure_speed) * heading(entry_yaw)
                    if not clear_segment(start, origin, obstacles):
                        continue
                    for sweep in (0., .35, .65):
                        staging = origin + sweep * (point - origin)
                        lead = None
                        launch_speed = departure_speed
                        if sweep:
                            direction = 1. if (point - origin) @ heading(entry_yaw) >= 0 else -1.
                            launch_speed = direction * .065
                            if direction * departure_speed < 0:
                                continue
                            lead = connection(origin, staging, entry_yaw, entry_yaw,
                                              departure_speed, launch_speed,
                                              obstacles, self.config, navigation, direction)
                            if lead is None:
                                continue
                        samples = moving_turn(staging, point, entry_yaw, exit_yaw, launch_speed,
                                              terminal_speed, obstacles, self.config, navigation)
                        if samples is None:
                            continue
                        if lead is not None:
                            samples = np.vstack([lead, samples[1:]])
                        candidates.append((len(samples) * self.dt + brake_time, samples, origin,
                                           brake_time, entry_yaw, False, mode, departure_speed))
            if candidates:
                break
        if not candidates:
            raise ValueError(f"No continuous connection from {start.round(3)} to {point.round(3)} in {phase}")
        _, samples, origin, brake_time, begin, pivot_end, mode, departure_speed = min(
            candidates, key=lambda item: item[0])
        if brake_time:
            target = self.base.copy()
            target[:2] = origin
            self.add(phase, brake_time, base=target, speed=departure_speed, stop_reason="direction_reversal")
        self.turn(begin, phase)
        target = self.base.copy()
        target[[0, 1, 4]] = samples[-1]
        self.add(phase, 0., base=target, speed=0. if pivot_end else terminal_speed,
                 navigation_samples=samples)
        if pivot_end:
            self.turn(exit_yaw, phase)
        self.events.append({"name": f"navigation_{phase.lower()}", "ball_id": self.ball,
                            "frame": self.frame, "time_s": self.frame * self.dt, "mode": mode})

    def connect_aligned(self, point, obstacles, phase, exit_yaw, terminal_speed):
        """Travel forward on each leg, with a stationary pivot before the grasp runway."""
        if np.linalg.norm(self.velocity[:2]) > 1e-6:
            raise ValueError("Aligned navigation requires a stopped approach origin")
        point = np.asarray(point)
        start = self.base[:2]
        axis = heading(exit_yaw)
        candidates = []
        direct = forward_runway(start, point, exit_yaw) and clear_segment(start, point, obstacles)
        if direct:
            candidates.append((0., []))
        for distance in (() if direct else (.24, .40, .62, .84)):
            entry = point - distance * axis
            if not clear_segment(entry, point, obstacles):
                continue
            try:
                legs = route_waypoints(start, entry, obstacles)
            except ValueError:
                continue
            angle = self.base[4]
            score = distance / self.config["travel_speed"]
            origin = start
            for end in legs:
                delta = end - origin
                length = np.linalg.norm(delta)
                if length > 1e-6:
                    bearing = unwrap_near(np.arctan2(delta[1], delta[0]), angle)
                    score += length / self.config["travel_speed"]
                    score += 1.875 * abs(bearing - angle) / self.config["turn_rate"]
                    angle = bearing
                origin = end
            score += 1.875 * abs(unwrap_near(exit_yaw, angle) - angle) / self.config["turn_rate"]
            candidates.append((score, legs))
        if not candidates:
            raise ValueError(f"No aligned runway from {start.round(3)} to {point.round(3)}")
        for waypoint in min(candidates, key=lambda item: item[0])[1]:
            self.move(waypoint, phase)
        self.turn(exit_yaw, phase)
        self.event("grasp_heading_aligned")
        aligned = self.frame
        target = self.base.copy()
        target[:2] = point
        self.add(phase, 0., base=target, speed=terminal_speed, path=self.config["travel_speed"])
        self.events.append({"name": f"navigation_{phase.lower()}", "ball_id": self.ball,
                            "frame": self.frame, "time_s": self.frame * self.dt, "mode": "aligned_segments"})
        return aligned

    def pick_entry_distance(self):
        if not self.continuous:
            return 0.
        return (self.navigation.get("pick_runway_m", .23) if self.navigate_continuously
                else self.config.get("rolling_entry_distance", 0.))

    def serialize(self):
        clip = {name: np.concatenate([segment[name] for segment in self.segments])
                for name in self.segments[0]}
        clip["time"] = self.dt * np.arange(self.frame + 1)
        if self.arm_windows or self.arm_approaches:
            clip["arm_phase"] = clip["task_phase"].copy()
        for phase, start, end, first, last, wrist_position, options in self.arm_windows:
            frames = slice(start, end + 1)
            u = np.linspace(0, 1, end - start + 1)
            pose = clip["base_pos"][frames]
            rotation = clip["base_rotation"][frames]
            ee, axes, weight, world_to_body = arm_samples(u, pose, rotation, first, last, **options)
            if wrist_position is not None:
                ee = wrist_position(u, (end - start) * self.dt, pose, rotation)
            clip["ee_position"][frames] = ee
            clip["ee_rotation"][frames] = axes
            clip["tcp_body_weight"][frames] = weight
            clip["world_to_body_blend"][frames] = world_to_body
            clip["tcp_reference_frame_mode"][frames] = reference_frame_mode(weight)
            clip["arm_phase"][start + 1:end + 1] = phase
        if self.arm_approaches:
            clip["arm_approaches"] = tuple(self.arm_approaches)
            for start, end, *_ in self.arm_approaches:
                clip["arm_phase"][start + 1:end + 1] = "ARM_APPROACH"
                clip["tcp_body_weight"][start:end] = 1.
                clip["tcp_body_weight"][end] = 0.
                clip["world_to_body_blend"][start:end + 1] = 0.
                clip["tcp_reference_frame_mode"][start:end] = "BODY"
                clip["tcp_reference_frame_mode"][end] = "WORLD"
        return clip

    def fork(self):
        trial = copy(self)
        trial.segments, trial.events, trial.order = self.segments.copy(), self.events.copy(), self.order.copy()
        trial.arm_windows = self.arm_windows.copy()
        trial.arm_approaches = self.arm_approaches.copy()
        return trial


def clear_segment(start, end, obstacles):
    delta = np.asarray(end) - start
    squared = max(delta @ delta, 1e-12)
    return all(np.linalg.norm(start + np.clip((center - start) @ delta / squared, 0., 1.) * delta - center)
               >= radius for center, radius in obstacles)


def route_waypoints(start, point, obstacles):
    if clear_segment(start, point, obstacles):
        return [point]
    candidates = [center + (radius + .16) * heading(angle)
                  for center, radius in obstacles for angle in np.arange(8) * np.pi / 4]
    feasible = [x for x in candidates
                if clear_segment(start, x, obstacles) and clear_segment(x, point, obstacles)]
    if not feasible:
        raise ValueError(f"No clearance for route {start.round(3)} to {np.round(point, 3)}")
    return [min(feasible, key=lambda x: np.linalg.norm(x - start) + np.linalg.norm(x - point)), point]


def approach_candidates(plan, remaining, template, ball_id, *, random_scene=False):
    ball = plan.ball_positions[ball_id, :2]
    direct = np.arctan2(*(ball - plan.base[:2])[::-1])
    obstacles = [(plan.ball_positions[i, :2], .50) for i in remaining if i != ball_id] + [(plan.basket, .62)]
    offset = template["preferred_grasp_offset"]
    choices = []
    angles = (0., .35, -.35, .70, -.70, 1.05, -1.05, np.pi)
    if random_scene:
        angles += (1.40, -1.40, 1.75, -1.75, 2.10, -2.10, 2.45, -2.45, 2.80, -2.80)
    for delta in angles:
        yaw = unwrap_near(direct + delta, plan.base[4])
        target = grasp_base_position(ball, offset, yaw)
        axis = np.array([np.cos(yaw), np.sin(yaw)])
        rolling_entry = plan.pick_entry_distance()
        prepare = target - (.58 + rolling_entry if plan.continuous else .36) * axis
        travel_after_grasp = .63 if random_scene and plan.navigate_continuously else .13
        if not clear_segment(prepare, target + travel_after_grasp * axis, obstacles):
            continue
        cost = np.linalg.norm(prepare - plan.base[:2]) + .12 * abs(yaw - plan.base[4])
        all_obstacles = [*obstacles, (ball, .52)]
        clear_entry = clear_segment(plan.base[:2], prepare, all_obstacles)
        if not clear_entry:
            cost += 1.
        direct = clear_entry and forward_runway(plan.base[:2], prepare, yaw)
        choices.append(((plan.aligned_approach and not direct, cost), yaw, prepare, target, all_obstacles))
    return [item[1:] for item in sorted(choices, key=lambda item: item[0])]


def pick_approach(plan, remaining, template, ball_id=None):
    if ball_id is None:
        ball_id = min(remaining, key=lambda i: np.linalg.norm(plan.ball_positions[i, :2] - plan.base[:2]))
    choices = approach_candidates(plan, remaining, template, ball_id)
    if not choices:
        raise ValueError(f"No grasp approach for ball {ball_id}")
    return ball_id, *choices[0]


def pick(plan, template, bridge, yaw, target, static=False):
    cfg = plan.config
    point = plan.ball_positions[plan.ball]
    base = plan.base.copy()
    orientation = grasp_rotation(yaw, cfg["grasp_tilt"], cfg["jaw_roll"])
    direction = np.array([np.cos(yaw), np.sin(yaw)])
    pre = point + [0, 0, cfg["pregrasp_height"]]
    lift = point + [0, 0, cfg["lift_height"]]
    match, descend, close, raise_time = .20, .44, .36, .54
    speed = 0. if static else cfg["grasp_speed"]
    interval_lo, interval_hi = template["valid_grasp_forward_interval"]
    near = cfg["grasp_offset"] - speed * (raise_time + close / 2)
    far = cfg["grasp_offset"] + speed * (match + descend + close / 2)
    if not interval_lo <= near <= far <= interval_hi:
        raise ValueError(f"Grasp compensation [{near:.3f}, {far:.3f}] exceeds the calibrated interval")

    def at(offset, height=None, pitch=None):
        result = base.copy()
        result[:2] = target + speed * offset * direction
        result[2] = plan.floor + template["preferred_body_height"] if height is None else height
        result[3] = template["preferred_body_pitch"] if pitch is None else pitch
        return result

    t0 = -(match + descend + close / 2)
    halfway = (plan.base + at(t0)) / 2
    halfway[4] = yaw
    midway_speed = 0. if static else .14
    plan.add("PREPARE", 1.30, base=halfway, speed=midway_speed, arm=bridge)
    plan.add("PRE_GRASP", 1.32, base=at(t0), speed=speed, arm=(pre, orientation, False))
    plan.event("pregrasp")
    plan.add("VELOCITY_MATCH", match, base=at(t0 + match), speed=speed)
    plan.event("descend_start")
    plan.add("DESCEND", descend, base=at(-close / 2), speed=speed, arm=(point, orientation, False))
    plan.event("grasp_start")
    plan.add("GRASP", close, base=at(close / 2), speed=speed, jaws=template["hold_slide_m"])
    plan.event("grasp_end")
    plan.add("LIFT", raise_time, base=at(close / 2 + raise_time), speed=speed, arm=(lift, orientation, False))
    plan.event("lift_end")
    post = at(0., plan.stand, 0.)
    post[:2] = plan.base[:2] + (.075 if speed else 0.) * direction
    plan.add("LIFT", 1.60, base=post, arm=bridge)
    plan.add("TRANSPORT", 1.16, arm=plan.carry)


def continuous_pick(plan, template, bridge, yaw, target, approach_start):
    config = plan.config
    timing = config.get("arm_timing")
    boundary = plan.boundary_approach
    coordinated = boundary or (timing and timing.get("continuous_approach"))
    point = plan.ball_positions[plan.ball]
    axes = grasp_rotation(yaw, config["grasp_tilt"], config["jaw_roll"])
    heading = np.array([np.cos(yaw), np.sin(yaw)])
    speed = config["grasp_speed"]
    match, descend, close = .10, .30, .36
    safety = .24
    start = -(match + descend + close / 2)
    end = close / 2 + safety
    preferred = template["preferred_grasp_offset"]
    min_offset, max_offset = template["valid_grasp_forward_interval"]
    if not min_offset <= preferred - speed * end <= preferred - speed * start <= max_offset:
        raise ValueError(f"Grasp {speed:.3f} m/s requires calibrated forward offsets "
                         f"[{preferred-speed*end:.3f}, {preferred-speed*start:.3f}] m, "
                         f"available [{min_offset:.3f}, {max_offset:.3f}] m")

    def at(time, height=None, pitch=None):
        return np.r_[target + speed * time * heading,
                     plan.floor + config["pick_height"] if height is None else height,
                     config["pick_pitch"] if pitch is None else pitch, yaw]

    pre = point + [0., 0., config["pregrasp_height"]]
    safe = point + [0., 0., config["safe_lift_height"]]
    pre_arm, grasp_arm = (pre, axes, False), (point, axes, False)
    deploy_arm = plan.carry if boundary else bridge
    if not boundary and timing and timing.get("goal_conditioned_deployment"):
        deploy_arm = deployment_pose(at(0.), point, axes, config["pregrasp_height"],
                                     timing.get("deployment_forward_margin_m", 0.))
    prepare_start, carry_arm = plan.frame, plan.arm
    half = (plan.base + at(start)) / 2
    plan.add("PREPARE", 1.35, base=half, speed=.21, arm=deploy_arm)
    prepare_end = plan.frame
    plan.add("PRE_GRASP", 1.25, base=at(start), speed=speed, arm=None if boundary else pre_arm)
    pregrasp_end = plan.frame
    plan.add("VELOCITY_MATCH", match, base=at(start + match), speed=speed)
    descend_start = plan.frame
    plan.add("DESCEND", descend, base=at(-close / 2), speed=speed, arm=grasp_arm)
    if timing:
        descend_start = plan.frame - round((plan.frame - descend_start) * timing["descend_scale"])
        new_pregrasp_end = descend_start - round(match / plan.dt)
        new_prepare_end = max(approach_start + 1,
                              new_pregrasp_end - round((pregrasp_end - prepare_end) * timing["pregrasp_scale"]))
        deploy = max(approach_start, new_prepare_end - round((prepare_end - prepare_start) * timing["prepare_scale"]))
        if boundary:
            plan.schedule_approach(deploy, plan.frame, carry_arm, grasp_arm)
        elif coordinated:
            plan.schedule_arm("PRE_GRASP", deploy, new_pregrasp_end, carry_arm, pre_arm,
                              world_handoff=timing.get("pregrasp_world_handoff", .89), handoff_anchor=deploy_arm)
        else:
            plan.schedule_arm("PREPARE", deploy, new_prepare_end, carry_arm, deploy_arm)
            plan.schedule_arm("PRE_GRASP", new_prepare_end, new_pregrasp_end, deploy_arm, pre_arm,
                              world_handoff=timing.get("pregrasp_world_handoff", .70),
                              approach_standoff=timing.get("pregrasp_standoff_m", 0.))
        if not boundary:
            plan.schedule_arm("VELOCITY_MATCH", new_pregrasp_end, descend_start, pre_arm, pre_arm)
            plan.schedule_arm("DESCEND", descend_start, plan.frame, pre_arm, grasp_arm)
        plan.event("arm_deploy_start", frame=deploy)
        pregrasp_end = new_pregrasp_end
    plan.event("pregrasp", frame=pregrasp_end)
    plan.event("descend_start", frame=descend_start)
    plan.event("grasp_start")
    plan.add("GRASP", close, base=at(close / 2), speed=speed, jaws=template["hold_slide_m"])
    plan.event("grasp_end")
    plan.add("LIFT", safety, base=at(end), speed=speed, arm=(safe, axes, False))
    plan.event("safe_lift")
    safe_frame = plan.frame

    blend_time = .42
    blend_end = at(end + blend_time)
    body_rotation = Rotation.from_euler("ZYX", [yaw, blend_end[3], 0.]).as_matrix()
    lift = np.r_[point[:2] + .5 * speed * blend_time * heading, point[2] + config["lift_height"]]
    lifted_local = body_rotation.T @ (lift - blend_end[:3])
    lifted_axes = body_rotation.T @ axes

    def lift_during_blend(u, duration, pose, rotation):
        alpha = smootherstep(u)
        world_lift = quintic_hermite(safe, lift, 0, 0, 0, 0, duration, u)
        body_lift = pose[:, :3] + rotation @ lifted_local
        return world_lift + alpha[:, None] * (body_lift - world_lift)

    lifted_arm = (lifted_local, lifted_axes, True)
    plan.add("LIFT", blend_time, base=blend_end, speed=speed, arm=lifted_arm, wrist_position=lift_during_blend)
    lift_end = plan.frame
    arm_lift_end = lift_end
    if timing:
        arm_lift_end = safe_frame + round((lift_end - safe_frame) * timing["lift_scale"])
        # The base hands off to its original recovery gait at this boundary.
        plan.event("pick_support_end")
        plan.schedule_arm("LIFT", safe_frame, arm_lift_end, (safe, axes, False), lifted_arm,
                          wrist_position=lift_during_blend)
    plan.event("lift_end", frame=arm_lift_end)
    if plan.forward_transport:
        # Preserve the recovery and retraction time budget while braking to rest.
        duration = plan.speed_transition_time(np.linalg.norm(plan.velocity[:2]), 1.40 + 1.48)
        recovery = plan.base.copy()
        recovery[:2] += .5 * duration * plan.velocity[:2]
        recovery[2:4] = [plan.stand, 0.]
        plan.add("RECOVER", duration, base=recovery, arm=plan.carry)
        plan.schedule_arm("RECOVER", arm_lift_end, plan.frame, lifted_arm, plan.carry)
        plan.event("carry_ready")
        return

    recovery = at(end + blend_time, plan.stand, 0.)
    recovery[:2] += .27 * heading
    plan.add("RECOVER", 1.40, base=recovery, speed=.24, arm=None if boundary else bridge)
    recovery_end = plan.frame
    finish = recovery.copy()
    exit_speed = config.get("carry_exit_speed", 0.)
    # Match distance to the mean endpoint speed on the moving carry segment.
    carry_time = 1.48
    carry_distance = .5 * (.24 + exit_speed) * carry_time if exit_speed else .19
    finish[:2] += carry_distance * heading
    plan.add("TRANSPORT", carry_time, base=finish, speed=exit_speed, arm=plan.carry)
    if coordinated:
        plan.schedule_arm("RECOVER", arm_lift_end, plan.frame, lifted_arm, plan.carry)
    elif timing:
        arm_recovery_end = recovery_end + arm_lift_end - lift_end
        plan.schedule_arm("RECOVER", arm_lift_end, arm_recovery_end, lifted_arm, bridge)
        plan.schedule_arm("TRANSPORT", arm_recovery_end, plan.frame, bridge, plan.carry)
    plan.event("carry_ready")
    if exit_speed and not plan.navigate_continuously:
        brake_time = .80
        finish[:2] += .5 * exit_speed * brake_time * heading
        plan.add("TRANSPORT", brake_time, base=finish, stop_reason="direction_reversal")


def predicted_drop(position, velocity, floor_center):
    gravity = 9.81
    duration = (velocity[2] + np.sqrt(velocity[2]**2 + 2 * gravity * (position[2] - floor_center))) / gravity
    landing = position + velocity * duration - [0., 0., .5 * gravity * duration**2]
    return duration, landing


def basket_slots(scene, rear_shift=0., *, offsets_m=None):
    """Validate explicit release slots or scale the default pattern."""
    inner = np.asarray(scene["basket_inner_size"])
    if offsets_m is None:
        offsets = np.array([[.115, .07], [-.115, .07], [.115, -.07], [-.115, -.07], [0., .07], [0., -.07]])
        xy = offsets * inner / np.array([.45, .35])
        xy[xy[:, 1] < 0., 1] += rear_shift
    else:
        xy = np.asarray(offsets_m, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise ValueError("basket_slot_offsets_m must contain finite basket-centered XY points")
    radius = max(ball["radius"] for ball in scene["balls"])
    usable = []
    for index, point in enumerate(xy):
        if (np.all(np.abs(point) + radius + .005 < inner / 2)
                and all(np.linalg.norm(point - other) >= 2 * radius + .005 for other in usable)):
            usable.append(point)
        elif offsets_m is not None:
            raise ValueError(f"Basket slot {index} at offset {point} is too close to the rim or another slot")
    if len(usable) < len(scene["balls"]):
        raise ValueError(f"Basket fits only {len(usable)} safe deposition slots for {len(scene['balls'])} balls")
    return np.asarray(scene["basket_pose"][:2]) + usable


def place(plan, scene, template, bridge, remaining, xy, *, check_runway=False):
    start_xy = plan.base[:2]
    delta = np.asarray(xy) - start_xy
    yaw = unwrap_near(np.arctan2(delta[1], delta[0]), plan.base[4]) if plan.forward_transport else -np.pi / 2
    axis = heading(yaw)
    end_base = grasp_base_position(xy, plan.config["place_offset"], yaw)
    approach = end_base - (.52 if plan.continuous else .26) * axis
    remaining_balls = [(plan.ball_positions[i, :2], .50) for i in remaining]
    obstacles = remaining_balls + [(plan.basket, .60)]
    runway_end = end_base + .03 * axis
    if check_runway and not plan.forward_transport and not clear_segment(approach, runway_end, obstacles):
        raise ValueError("Basket release runway obstructed")
    timing = plan.config.get("arm_timing")
    first_place_time, second_place_time = 1.30, 1.36
    approach_start = plan.frame
    if plan.forward_transport:
        if (approach - start_xy) @ axis <= 0.:
            raise ValueError(f"Loaded ball {plan.ball}: release {np.round(xy, 3)} is too close to "
                             f"start {start_xy.round(3)} for a forward placement runway")
        # The basket disk protects the travel leg. Inside the placement
        # runway, the full geometry audit checks the actual rectangular rim.
        if (not clear_segment(start_xy, approach, obstacles)
                or not clear_segment(approach, runway_end, remaining_balls)):
            positions = [(center.round(3).tolist(), radius) for center, radius in obstacles]
            raise ValueError(f"Loaded ball {plan.ball}: direct route from {start_xy.round(3)} via "
                             f"{approach.round(3)} to {runway_end.round(3)} obstructed. "
                             f"Obstacles (XY, radius): {positions}")
        approach_start = plan.transport_forward(approach, yaw, .10)
    elif plan.navigate_continuously:
        plan.connect(approach, obstacles, "TRANSPORT", yaw, .10)
    else:
        plan.route(approach, obstacles, "TRANSPORT", yaw)
        plan.turn(yaw, "TRANSPORT")
    release_yaw = plan.base[4]
    release = np.r_[xy, scene["floor_height"] + plan.config["release_height"]]
    tilt = plan.config.get("release_tilt", plan.config["grasp_tilt"])
    jaw_roll = plan.config.get("release_jaw_roll", plan.config["jaw_roll"])
    rotation = grasp_rotation(release_yaw, tilt, jaw_roll)
    place_speed = plan.navigation.get("place_speed", 0.) if plan.navigate_continuously else 0.
    if not 0. <= place_speed <= .10:
        raise ValueError("Place speed must be between 0 and 0.10 m/s")
    boundary = plan.boundary_approach
    goal_deployment = timing and timing.get("goal_conditioned_deployment")
    if plan.continuous:
        place_start, carry_arm = plan.frame, plan.arm
        deploy_arm = plan.carry if boundary else bridge
        if not boundary and goal_deployment:
            base_at_release = plan.base.copy()
            base_at_release[:2] = end_base
            deploy_arm = deployment_pose(base_at_release, release, rotation,
                                         plan.config.get("release_lift_m", .08),
                                         timing.get("deployment_forward_margin_m", 0.))
        plan.event("place_start")
        target = plan.base.copy()
        target[:2] = (end_base + approach) / 2
        plan.add("PLACE", first_place_time, base=target, speed=.23, arm=deploy_arm)
        deploy_frame = plan.frame
        target[:2] = end_base - .18 * place_speed * axis
        plan.add("PLACE", second_place_time, base=target, speed=place_speed, arm=(release, rotation, False))
        if timing:
            deploy_end = max(approach_start + 1,
                             plan.frame - round((plan.frame - deploy_frame) * timing["place_scale"]))
            start = max(approach_start, deploy_end - round((deploy_frame - place_start) * timing["place_scale"]))
            if boundary:
                plan.schedule_approach(start, plan.frame, carry_arm, plan.arm)
                if plan.forward_transport:
                    plan.event("place_runway_start", frame=start)
            elif timing.get("continuous_approach"):
                plan.schedule_arm("PLACE", start, plan.frame, carry_arm, plan.arm,
                                  world_handoff=timing.get("place_world_handoff", .82), handoff_anchor=deploy_arm)
            else:
                plan.schedule_arm("PLACE", start, deploy_end, carry_arm, deploy_arm)
                plan.schedule_arm("PLACE", deploy_end, plan.frame, deploy_arm, plan.arm, world_handoff=.70)
            plan.event("place_arm_deploy_start", frame=start)
    else:
        plan.move(end_base, "TRANSPORT", heading=yaw)
        plan.add("PLACE", 1.12, arm=bridge)
        plan.add("PLACE", 1.24, arm=(release, rotation, False))
    plan.event("place_ready")
    # The ball detaches as the jaws leave their holding opening.
    if place_speed:
        target = plan.base.copy()
        target[:2] = end_base
        plan.add("RELEASE", .18, base=target, speed=place_speed, jaws=template["hold_slide_m"] + .0015)
    else:
        plan.add("RELEASE", .18, jaws=template["hold_slide_m"] + .0015)
    plan.event("release")
    if plan.continuous:
        clear = release.copy()
        clear[:2] -= plan.config.get("release_retreat_m", .07) * axis
        clear[2] += plan.config.get("release_lift_m", .08)
        target = plan.base.copy()
        if place_speed:
            # Keep the TCP fixed across the sampled detachment instant.
            target[:2] = end_base + .04 * place_speed * axis
            plan.add("RELEASE", .04, base=target, speed=place_speed)
        retreat_start, release_arm = plan.frame, plan.arm
        target[:2] = end_base + .34 * place_speed * axis
        plan.add("RELEASE", .30 if place_speed else .34, base=target, speed=place_speed,
                 arm=(clear, rotation, False),
                 jaws=FINGER_TRAVEL, stop_reason="" if place_speed else "precise_release")
        plan.event("settled")
        retreat_end = plan.frame
        target = plan.base.copy()
        if place_speed:
            # Reverse smoothly after the jaw has cleared the rim. The base
            # velocity crosses zero once while the arm is still retracting.
            target[:2] += .64 * (place_speed - .10) / 2 * axis
            plan.add("TRANSITION", .64, base=target, speed=-.10, stop_reason="direction_reversal")
            if timing:
                end = min(plan.frame, retreat_start + round((retreat_end - retreat_start) * timing["release_clearance_scale"]))
                plan.schedule_arm("RELEASE", retreat_start, end, release_arm, plan.arm)
        retract_start, clear_arm = plan.frame, plan.arm
        target[:2] = end_base - .15 * axis
        plan.add("TRANSITION", 1.08, base=target, speed=-.20, arm=None if boundary else bridge)
        target[:2] = end_base - .32 * axis
        if plan.aligned_approach:
            pivot_radius = .66  # Existing basket travel disk plus pivot clearance.
            displacement = target[:2] - plan.basket
            if np.linalg.norm(displacement) < pivot_radius:
                along = displacement @ axis
                extra = along + np.sqrt(pivot_radius**2 - np.linalg.norm(displacement - along * axis)**2)
                target[:2] -= (extra + .01) * axis
            if not clear_segment(plan.base[:2], target[:2], remaining_balls):
                raise ValueError("Basket withdrawal to a stopped pivot is obstructed")
            plan.add("TRANSITION", 0., base=target, path=.20, arm=plan.carry,
                     stop_reason="withdrawal_stop")
        else:
            exit_speed = -.10 if plan.navigate_continuously else 0.
            plan.add("TRANSITION", 1.14 if exit_speed else 1.22, base=target, speed=exit_speed,
                     arm=plan.carry, stop_reason="direction_reversal")
        if boundary or goal_deployment:
            plan.schedule_arm("TRANSITION", retract_start, plan.frame, clear_arm, plan.carry)
    else:
        plan.add("RELEASE", .50, jaws=FINGER_TRAVEL)
        plan.event("settled")
        plan.add("TRANSITION", 1.24, arm=bridge)
        plan.add("TRANSITION", 1.12, arm=plan.carry)
    plan.event("retract_end")


def approach_and_pick(plan, template, bridge, geometry):
    yaw, pre, target, obstacles = geometry
    config = plan.config
    approach_start = plan.frame
    if plan.navigate_continuously:
        aligned = plan.connect(pre, obstacles, "APPROACH", yaw, .06)
        if plan.aligned_approach:
            approach_start = aligned
            yaw = plan.base[4]
    else:
        plan.route(pre, obstacles, "APPROACH", yaw)
        plan.turn(yaw, "APPROACH")
    lead = plan.pick_entry_distance()
    if lead:
        entry = plan.base.copy()
        entry[:2] += lead * np.array([np.cos(yaw), np.sin(yaw)])
        if plan.navigate_continuously:
            plan.add("APPROACH", 0., base=entry, speed=config["prepare_entry_speed"], path=.23)
        else:
            plan.add("APPROACH", 1.10, base=entry, speed=config["prepare_entry_speed"])
    plan.event("prepare")
    if plan.continuous:
        continuous_pick(plan, template, bridge, yaw, target, approach_start)
    else:
        pick(plan, template, bridge, yaw, target)


def random_pick_and_place(plan, scene, remaining, slots, template, bridge, stage, avoid):
    """Try the nearest usable target, then alternate directions and release slots."""
    targets = sorted(remaining, key=lambda i: (np.linalg.norm(plan.ball_positions[i, :2] - plan.base[:2]), i))
    last_error = "no unobstructed grasp runway"
    for ball in targets:
        geometries = approach_candidates(plan, remaining, template, ball, random_scene=True)
        excluded = avoid.get("heading", {}).get(ball, [])
        geometries = [g for g in geometries
                      if all(abs(unwrap_near(g[0], yaw) - yaw) > .30 for yaw in excluded)]
        for geometry in geometries if plan.aligned_approach else geometries[:8]:
            trial = plan.fork()
            trial.ball = ball
            trial.order.append(ball)
            try:
                approach_and_pick(trial, template, bridge, geometry)
            except ValueError as exc:
                last_error = str(exc)
                continue
            if stage == "dynamic_grasp":
                return trial, None
            for slot, xy in slots.items():
                if slot in avoid.get("slot", {}).get(ball, []):
                    continue
                placed = trial.fork()
                try:
                    place(placed, scene, template, bridge, remaining - {ball}, xy, check_runway=True)
                except ValueError as exc:
                    last_error = str(exc)
                    continue
                next(event for event in placed.events[len(trial.events):]
                     if event["name"] == "release")["basket_slot"] = slot
                return placed, slot
    raise ValueError(f"No complete pick/place route for remaining balls {targets}: {last_error}")


def plan_reference(stage, scene, config, template, arm, navigation=None, *, avoid=None):
    timing = config.get("arm_timing")
    approach = config.get("arm_approach")
    if approach is not None and (approach != "boundary_constrained" or not timing):
        raise ValueError("arm_approach requires boundary_constrained with continuous arm_timing")
    loaded_transport = (navigation or {}).get("loaded_transport")
    if loaded_transport is not None and (loaded_transport != "turn_then_forward" or approach is None
                                         or navigation.get("mode") not in (
                                             "combined_motion", "continuous_path", "aligned_segments")):
        raise ValueError("navigation.loaded_transport requires turn_then_forward with continuous navigation "
                         "and boundary_constrained arm_approach")
    if timing:
        if config.get("timeline") != "continuous":
            raise ValueError("arm_timing requires the continuous ball timeline")
        scales = ("prepare_scale", "pregrasp_scale", "descend_scale", "lift_scale", "place_scale",
                  "release_clearance_scale")
        for name in scales:
            if name not in timing or not 1. <= timing[name] <= 2.:
                raise ValueError(f"arm_timing.{name} must be between 1 and 2")
        if approach is None:
            if not 0. <= timing.get("pregrasp_world_handoff", .70) < 1.:
                raise ValueError("arm_timing.pregrasp_world_handoff must be in [0, 1)")
            if not 0. <= timing.get("place_world_handoff", .82) < 1.:
                raise ValueError("arm_timing.place_world_handoff must be in [0, 1)")
            if timing.get("continuous_approach") and not timing.get("goal_conditioned_deployment"):
                raise ValueError("arm_timing.continuous_approach requires goal_conditioned_deployment")
            if not np.isfinite(timing.get("pregrasp_standoff_m", 0.)) or timing.get("pregrasp_standoff_m", 0.) < 0.:
                raise ValueError("arm_timing.pregrasp_standoff_m must be finite and nonnegative")
            if not 0. <= timing.get("deployment_forward_margin_m", 0.) <= .04:
                raise ValueError("arm_timing.deployment_forward_margin_m must be between 0 and 0.04")
    cp, cr = arm.evaluate(np.asarray(template["carry"]["arm_q"]))
    carry = (cp, cr, True)
    frozen_order = scene["task_order"].copy()
    plan = Timeline(scene, config, carry, navigation)
    bridge = None
    if not plan.boundary_approach or stage == "grasp":
        midpoint_p, midpoint_r = arm.evaluate(np.array([0., 1.66, -1.05, -.38, 0., 3.04]))
        bridge = (midpoint_p, midpoint_r, True)
    plan.add("APPROACH", .24 if plan.continuous else .6, stop_reason="task_start")
    if stage == "grasp":
        plan.ball = min(range(len(plan.ball_positions)), key=lambda i: np.linalg.norm(plan.ball_positions[i, :2]))
        plan.order = [plan.ball]
        target = grasp_base_position(plan.ball_positions[plan.ball, :2], config["grasp_offset"], 0.)
        # The static check uses the same frozen balls and a local static base spawn.
        scene["robot_initial_pose"][:2] = target.tolist()
        plan.base[:2] = target
        plan.segments[0]["base_pos"][:, :2] = target
        plan.segments[0]["ee_position"][:, :2] += target
        pick(plan, template, bridge, 0., target, static=True)
    elif stage == "locomotion":
        plan.move([.72, .0], "APPROACH")
        plan.turn(-.48, "TRANSITION")
        delta = np.array([np.sin(.48), np.cos(.48)]) * -.11
        plan.move(plan.base[:2] + delta, "TRANSITION", heading=plan.base[4], lateral=True)
        for height, pitch in ((plan.floor + config["pick_height"], config["pick_pitch"]), (plan.stand, 0.)):
            target = plan.base.copy()
            target[:2] += .32 * np.array([np.cos(target[4]), np.sin(target[4])])
            target[2:4] = [height, pitch]
            plan.add("PREPARE", 2.40, base=target)
    else:
        remaining = set(range(len(plan.ball_positions)))
        slots = (dict(enumerate(basket_slots(scene, config.get("rear_release_slot_shift_m", 0.),
                                             offsets_m=config.get("basket_slot_offsets_m"))))
                 if stage != "dynamic_grasp" else {})
        for index in range(1 if stage in ("dynamic_grasp", "single_ball") else len(remaining)):
            if not frozen_order and plan.navigate_continuously:
                plan, slot = random_pick_and_place(plan, scene, remaining, slots, template, bridge, stage, avoid or {})
            else:
                next_ball = frozen_order[index] if index < len(frozen_order) else None
                ball, *geometry = pick_approach(plan, remaining, template, next_ball)
                plan.ball = ball
                plan.order.append(ball)
                approach_and_pick(plan, template, bridge, geometry)
                slot = index if stage != "dynamic_grasp" else None
                if slot is not None:
                    place(plan, scene, template, bridge, remaining - {ball}, slots[slot])
            remaining.remove(plan.ball)
            if slot is not None:
                del slots[slot]
    plan.ball = -1
    if plan.navigate_continuously and np.linalg.norm(plan.velocity[:2]) > 1e-6:
        target = plan.base.copy()
        target[:2] += .40 * plan.velocity[:2]
        plan.add("FINISH", .80, base=target, stop_reason="task_finish")
    plan.add("FINISH", .26 if plan.continuous else .6, stop_reason="task_finish")
    scene["task_order"] = plan.order
    return plan.serialize(), sorted(plan.events, key=lambda event: event["frame"])
