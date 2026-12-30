"""Deterministic rolling support, crawl and diagonal M1 wheel steps."""

import numpy as np

from .scene import UP
from .trajectories import derivative, integrate, quintic_hermite, smootherstep, swing_bump


DIAGONALS = ((0, 3), (1, 2))


def wheel_rates(center_velocity, carrier_omega, axis, arm):
    direction = np.cross(axis, UP)
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    without_spin = center_velocity + np.cross(carrier_omega, arm)
    spin = np.cross(axis, arm)
    rate = -np.sum(without_spin * direction, axis=-1) / np.sum(spin * direction, axis=-1)
    velocity = without_spin + rate[..., None] * spin
    rolling = np.sum(velocity * direction, axis=-1)
    lateral_direction = np.cross(UP, direction)
    lateral = np.sum(velocity * lateral_direction, axis=-1)
    return rate, rolling, lateral


def plan_wheel_rates(ik, position, rotation, omega, leg_q, dt, clearance=None):
    q = leg_q.reshape(-1, 4, 3)
    qd = derivative(q, dt)
    axis = ik.axis(rotation, q)
    carrier = (omega[:, None, :] + rotation[:, None, :, 0] * qd[..., :1]
               + axis * qd[..., 1:].sum(axis=-1, keepdims=True))
    arm = ik.arm_to_contact(axis)
    rate, residual, lateral = wheel_rates(derivative(position, dt), carrier, axis, arm)
    contact = position + arm
    contact[..., 2] = position[..., 2] - ik.depth(axis)
    if clearance is None:
        clearance = np.zeros(position.shape[:2])
    mask = clearance == 0
    stance = np.linalg.norm(derivative(position, dt)[..., :2], axis=-1) < .015
    phase = np.where(mask, np.where(stance, "STANCE", "ROLLING"), "SWING")
    for leg in range(4):
        for i, j in np.flatnonzero(np.diff(np.r_[False, ~mask[:, leg], False])).reshape(-1, 2):
            u = np.arange(1, j - i + 1) / (j - i + 1)
            rate[i:j, leg] = rate[i - 1, leg] + smootherstep(u) * (rate[j, leg] - rate[i - 1, leg])
    return {
        "wheel_q": integrate(rate, dt), "wheel_qd": rate, "wheel_axis_world": axis,
        "contact_point": contact, "contact_mask": mask, "contact_phase": phase,
        "wheel_clearance": clearance,
        "rolling_residual": np.where(mask, residual, 0.),
        "lateral_slip_residual": np.where(mask, lateral, 0.),
    }


def support_geometry(points, com):
    center = points.mean(axis=1)
    relative = points - center[:, None]
    order = np.argsort(np.arctan2(relative[..., 1], relative[..., 0]), axis=1)
    polygon = np.take_along_axis(points, order[..., None], axis=1)
    edge = np.roll(polygon, -1, axis=1) - polygon
    normal = np.stack([-edge[..., 1], edge[..., 0]], axis=-1)
    lengths = np.linalg.norm(edge, axis=-1, keepdims=True)
    normal /= np.maximum(lengths, 1e-10)
    distances = np.sum((com[:, None, :2] - polygon) * normal, axis=-1)
    return distances, normal


def support_margin(points, com, mask=None):
    if mask is None or mask.all():
        return support_geometry(points[..., :2], com)[0].min(axis=1)
    margin = np.full(len(points), -1.)
    for wheel_mask in np.unique(mask, axis=0):
        frames = np.all(mask == wheel_mask, axis=1)
        xy = points[frames][:, wheel_mask, :2]
        if wheel_mask.sum() >= 3:
            margin[frames] = support_geometry(xy, com[frames])[0].min(axis=1)
        elif wheel_mask.sum() == 2:
            origin, end = xy[:, 0], xy[:, 1]
            edge = end - origin
            relative = com[frames, :2] - origin
            progress = np.clip(np.sum(relative * edge, axis=1) / np.maximum(np.sum(edge**2, axis=1), 1e-10), 0, 1)
            margin[frames] = -np.linalg.norm(relative - progress[:, None] * edge, axis=1)
    return margin


def support_correction(points, com, mask, locked, dt, config):
    """Move the base toward the actual support triangle before lift-off."""
    shift = np.zeros((len(points), 3))
    blend = max(1, round(config["support_blend_s"] / dt))
    for leg in range(4):
        others = np.arange(4) != leg
        for start, end in np.flatnonzero(np.diff(np.r_[False, ~mask[:, leg], False])).reshape(-1, 2):
            distance, normal = support_geometry(points[start:end, others, :2], com[start:end])
            worst = np.unravel_index(distance.argmin(), distance.shape)
            deficit = np.clip(config["support_goal_m"] - distance[worst], 0., config["correction_limit_m"])
            if deficit == 0.:
                continue
            left = max(0, start - blend)
            right = min(len(points), end + blend)
            before = np.flatnonzero(locked[left:start])
            after = np.flatnonzero(locked[end:right])
            if len(before):
                left += before[-1] + 1
            if len(after):
                right = end + after[0]
            idx = np.arange(left, right)
            envelope = smootherstep(np.minimum((idx - left) / max(1, start - left),
                                               (right - 1 - idx) / max(1, right - end)))
            shift[idx, :2] += envelope[:, None] * deficit * normal[worst]
    return shift


def rolling_axes(axis):
    direction = np.cross(axis, UP)
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    return direction, np.cross(UP, direction)


def backward_rate(values, dt):
    return np.diff(values, axis=0, prepend=values[:1]) / dt


def body_command(velocity, yaw, dt, *, causal=False):
    forward = np.c_[np.cos(yaw), np.sin(yaw)]
    lateral = np.c_[-forward[:, 1], forward[:, 0]]
    xy = velocity[:, :2]
    yaw_rate = backward_rate(yaw, dt) if causal else derivative(yaw, dt)
    return np.c_[np.sum(xy * forward, axis=1), np.sum(xy * lateral, axis=1), yaw_rate]


def predict_twist(base, rotation, yaw, twist, seconds):
    """Extrapolate the current body twist over a local landing horizon."""
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array([[c, s], [-s, c]])
    angle = seconds * twist[2]
    cross = np.array([-twist[1], twist[0]])
    displacement = seconds[:, None] * (
        np.sinc(angle / np.pi)[:, None] * twist[:2]
        + (np.sin(angle / 2) * np.sinc(angle / (2 * np.pi)))[:, None] * cross
    )
    pose = np.broadcast_to(base, (len(seconds), 3)).copy()
    pose[:, :2] += displacement @ local
    c, s = np.cos(angle), np.sin(angle)
    planar = np.repeat(np.eye(3)[None], len(seconds), axis=0)
    planar[:, 0, 0] = planar[:, 1, 1] = c
    planar[:, 0, 1], planar[:, 1, 0] = -s, s
    return pose, planar @ rotation, yaw + angle


def causal_swing(ik, base, rotation, yaw, twist, floor, local_nominal, points,
                 start_v, previous_v, joint_reserve, pair, duration, dt, config):
    seconds = dt * np.r_[np.arange(duration + 1), duration + config["preview_s"] / dt]
    predicted, attitude, angles = predict_twist(base, rotation, yaw, twist, seconds)
    heading = np.c_[np.cos(angles), np.sin(angles)]
    lateral = np.c_[-heading[:, 1], heading[:, 0]]
    nominal = (predicted[:, None, :2] + heading[:, None] * local_nominal[:, 0, None]
               + lateral[:, None] * local_nominal[:, 1, None])
    legs = list(pair)
    end = duration
    # Score the stance wheels under the same causal extrapolation used for landing.
    projected = points + seconds[end] * start_v
    present = np.abs((nominal[0, legs] - points[legs]) @ lateral[0])
    future = np.abs((nominal[end, legs] - projected[legs]) @ lateral[end])
    urgency = np.maximum(present, future) + np.maximum(0., .045 - joint_reserve[legs])
    if urgency.max() < config["trigger_m"]:
        return None
    offset = (nominal[-1, legs] - nominal[end, legs]) @ lateral[end]
    offset = np.clip(offset, -config["lead_m"], config["lead_m"])
    u = np.linspace(0, 1, duration + 1)
    lift = config["clearance_m"] * swing_bump(u)
    sample_lift = np.zeros((len(u), 4))
    sample_lift[:, legs] = lift[:, None]
    current_acc = (start_v - previous_v) / dt
    for factor in (1., .5, 0.):
        landing = nominal[end].copy()
        landing[legs] += factor * offset[:, None] * lateral[end]
        _, landing_q, valid = ik.targets_from_wheel_xy(
            predicted[end], attitude[end], landing, np.zeros(4), floor)
        if not valid[legs].all():
            continue
        direction, _ = rolling_axes(ik.axis(attitude[end], landing_q.reshape(4, 3)))
        relative = landing - predicted[end, :2]
        velocity = twist[:2] @ np.stack((heading[end], lateral[end]))
        desired = velocity + twist[2] * np.c_[-relative[:, 1], relative[:, 0]]
        landing_v = np.sum(desired * direction[:, :2], axis=-1)[:, None] * direction[:, :2]
        path = quintic_hermite(points[legs], landing[legs], start_v[legs], landing_v[legs],
                               current_acc[legs], 0., seconds[end], u)
        sample_xy = nominal[:end + 1].copy()
        sample_xy[:, legs] = path
        _, _, valid = ik.targets_from_wheel_xy(predicted[:end + 1], attitude[:end + 1], sample_xy,
                                              sample_lift, floor)
        if valid[:, legs].all():
            return path, lift
    return None


def plan_contacts(ik, base, rotation, yaw, floor, dt, config, *, locked=None, obstacles=(),
                  com_offset=None, initial_contact=None):
    """Integrate supporting treads and schedule single wheels or alternating pairs."""
    gait = config.get("gait", "crawl")
    if gait not in ("crawl", "diagonal"):
        raise ValueError(f"Unknown wheel gait: {gait}")
    diagonal = gait == "diagonal"
    scheduler = config.get("scheduler", "preview")
    if scheduler not in ("preview", "causal") or (scheduler == "causal" and not diagonal):
        raise ValueError("Causal contact scheduling requires diagonal gait")
    causal = scheduler == "causal"
    count = len(base)
    locked = np.zeros(count, dtype=bool) if locked is None else locked
    heading = np.c_[np.cos(yaw), np.sin(yaw)]
    lateral = np.c_[-heading[:, 1], heading[:, 0]]
    rates = backward_rate if causal else derivative
    velocity = rates(base, dt)
    omega = np.c_[np.zeros((count, 2)), rates(yaw, dt)]
    # A pitched low stance folds the front knees close to their joint limit.
    # Let the front wheels roll forward through the descent to retain reserve.
    posture = smootherstep((base[0, 2] - base[:, 2]) / .17)
    longitudinal = ik.stand_xy[None, :, 0] + posture[:, None] * config["front_posture_lead_m"] * [1, 1, 0, 0]
    longitudinal_rate = rates(longitudinal, dt)
    nominal = (base[:, None, :2] + heading[:, None] * longitudinal[..., None]
               + lateral[:, None] * ik.stand_xy[None, :, 1:])
    xy = nominal.copy()
    clearance = np.zeros((count, 4))
    duration = round(config["swing_s"] / dt)
    lead = round(config["preview_s"] / dt)
    settle = round(config["settle_s"] / dt)
    u = np.linspace(0, 1, duration + 1)
    locked_sum = np.r_[0, np.cumsum(locked)]
    twist = body_command(velocity, yaw, dt, causal=causal)
    lateral_demand = abs(twist[:, 1:2] + twist[:, 2:] * ik.stand_xy[:, 0])
    if initial_contact is None and not causal and lateral_demand.max() < .0001:
        return xy, clearance

    def geometry(frame, points, lift):
        centers, joints, valid = ik.targets_from_wheel_xy(
            base[frame], rotation[frame], points, lift, floor, iterations=3)
        q = joints.reshape(4, 3)
        return centers, q, valid, ik.axis(rotation[frame], q)

    def rolling(frame, points, axis):
        relative = points - base[frame, :2]
        along = np.sum(relative * heading[frame], axis=1)
        direction, side = rolling_axes(axis)
        gain = config["recenter"] * smootherstep(np.linalg.norm(twist[frame]) / .08)
        # Nominal heading transport plus longitudinal recentering, projected
        # onto that wheel's actual rolling line.
        ideal_velocity = velocity[frame, :2] + omega[frame, 2] * np.c_[-relative[:, 1], relative[:, 0]]
        forward = longitudinal_rate[frame] + gain * (longitudinal[frame] - along)
        ideal_velocity += forward[:, None] * heading[frame]
        return np.sum(ideal_velocity * direction[:, :2], axis=1)[:, None] * direction[:, :2], side[:, :2]

    com_offset = np.zeros(3) if com_offset is None else com_offset
    free_frame = 0
    swinging = ()
    last_pair = ()
    swing_end = 0
    quiet = 0
    if initial_contact is not None:
        points, lift, support = initial_contact
        if np.count_nonzero(support) < 2:
            raise ValueError("Insufficient support at the measured start")
        xy[0] = points
        swinging = tuple(np.flatnonzero(~support))
        if swinging:
            swing_end = min(count - 1, max(2, duration // 2))
            free_frame = swing_end + settle
            last_pair = swinging if swinging in DIAGONALS else ()
            t = np.linspace(0., 1., swing_end + 1)
            xy[:swing_end + 1, list(swinging)] = points[list(swinging)]
            clearance[:swing_end + 1, list(swinging)] = (
                (1 - smootherstep(t))[:, None] * lift[list(swinging)]
            )
    _, q, _, axis = geometry(0, xy[0], clearance[0])
    for i in range(count - 1):
        start_v, side = rolling(i, xy[i], axis)
        if causal:
            demand = float(lateral_demand[i].max())
            quiet = quiet + 1 if i >= swing_end and demand < .016 else 0
            if quiet >= settle:
                last_pair = ()
            if i >= free_frame and not locked[i] and demand >= .024:
                # Reflection reverses yaw and lateral signs and swaps diagonals.
                spin = twist[i, 2]
                direction = spin if abs(spin) >= .08 else twist[i, 1]
                pair = DIAGONALS[int(direction < 0)] if not last_pair else (
                    DIAGONALS[1] if last_pair == DIAGONALS[0] else DIAGONALS[0])
                previous_v, _ = rolling(max(i - 1, 0), xy[i] - dt * start_v, axis)
                local = np.c_[longitudinal[i], ik.stand_xy[:, 1]]
                reserve = np.min(np.minimum(q - ik.limits[..., 0], ik.limits[..., 1] - q), axis=1)
                swing = causal_swing(ik, base[i], rotation[i], yaw[i], twist[i], floor, local,
                                     xy[i], start_v, previous_v, reserve, pair, duration, dt, config)
                if swing is not None:
                    end = i + duration
                    path, lift = swing
                    available = min(count, end + 1) - i
                    xy[i:i + available, list(pair)] = path[:available]
                    clearance[i:i + available, list(pair)] = lift[:available, None]
                    swinging, swing_end, free_frame, last_pair = pair, end, end + settle, pair
        elif i >= free_frame and i + duration < count:
            end = i + duration
            if not (locked_sum[end + 1] - locked_sum[i]):
                future = min(count - 1, end + lead)
                projected = xy[i] + start_v * ((end - i) * dt)
                error = np.sum((nominal[end] - projected) * lateral[end], axis=1)
                present = np.sum((nominal[i] - xy[i]) * lateral[i], axis=1)
                urgency = np.maximum(abs(error), abs(present))
                predicted_points = projected + start_v * ((future - end) * dt)
                _, preview_q, preview_valid, _ = geometry(future, predicted_points, np.zeros(4))
                reserve = np.min(np.minimum(preview_q - ik.limits[..., 0],
                                           ik.limits[..., 1] - preview_q), axis=1)
                if np.any(lateral_demand[i:future + 1] > .012):
                    urgency += np.where(preview_valid, np.maximum(0., .045 - reserve), .10)
                if diagonal:
                    groups = sorted(DIAGONALS, key=lambda pair: -urgency[list(pair)].max())
                    # A fresh turn or lateral segment can choose its first pair.
                    if i < free_frame + round(.60 / dt) and last_pair:
                        groups = [pair for pair in groups if pair != last_pair]
                else:
                    middle = (i + end) // 2
                    middle_points = xy[i] + start_v * ((middle - i) * dt)
                    patch = middle_points + ik.arm_to_contact(axis)[:, :2]
                    middle_com = (base[middle] + rotation[middle] @ com_offset)[None]
                    triangle_margin = np.array([
                        support_geometry(patch[np.arange(4) != leg][None], middle_com)[0].min()
                        for leg in range(4)])
                    merit = urgency + 1.5 * np.minimum(triangle_margin, 0.)
                    groups = [(leg,) for leg in np.argsort(-merit, kind="stable")]
                for group in groups:
                    legs = list(group)
                    if urgency[legs].max() < max(config["trigger_m"], urgency.max() * .60):
                        continue
                    future_offset = (nominal[future, legs] - nominal[end, legs]) @ lateral[end]
                    future_offset = np.clip(future_offset, -config["lead_m"], config["lead_m"])
                    for factor in (1., .5, 0.):
                        landing = nominal[end].copy()
                        landing[legs] += factor * future_offset[:, None] * lateral[end]
                        _, _, valid, landing_axis = geometry(end, landing, np.zeros(4))
                        if not valid[legs].all():
                            continue
                        landing_v, _ = rolling(end, landing, landing_axis)
                        previous_v, _ = rolling(max(i - 1, 0), xy[i] - dt * start_v, axis)
                        next_v, _ = rolling(min(end + 1, count - 1), landing + dt * landing_v, landing_axis)
                        swing_path = quintic_hermite(xy[i, legs], landing[legs], start_v[legs], landing_v[legs],
                                                      (start_v[legs] - previous_v[legs]) / dt,
                                                      (next_v[legs] - landing_v[legs]) / dt, duration * dt, u)
                        swing_lift = config["clearance_m"] * swing_bump(u)
                        sample_xy = nominal[i:end + 1].copy()
                        sample_xy[:, legs] = swing_path
                        sample_lift = np.zeros((len(u), 4))
                        sample_lift[:, legs] = swing_lift[:, None]
                        _, _, valid = ik.targets_from_wheel_xy(
                            base[i:end + 1], rotation[i:end + 1], sample_xy, sample_lift, floor)
                        if obstacles:
                            centers, radii = obstacles[:2]
                            active = True
                            if len(obstacles) == 3:
                                centers = centers[i:end + 1, None, :, :]
                                active = obstacles[2][i:end + 1, None, :]
                            delta = swing_path[:, :, None, :] - centers
                            clear = not np.any((np.linalg.norm(delta, axis=-1) <= radii + .10) & active)
                        else:
                            clear = True
                        if valid[:, legs].all() and clear:
                            xy[i:end + 1, legs] = swing_path
                            clearance[i:end + 1, legs] = swing_lift[:, None]
                            swinging, swing_end, free_frame = group, end, end + settle
                            last_pair = group
                            break
                    if swing_end == end:
                        break

        ground = np.ones(4, dtype=bool)
        if i < swing_end:
            ground[list(swinging)] = False
        guess = xy[i + 1].copy()
        guess[ground] = (xy[i] + dt * start_v)[ground]
        _, end_q, _, end_axis = geometry(i + 1, guess, clearance[i + 1])
        end_v, end_side = rolling(i + 1, guess, end_axis)
        arm = ik.arm_to_contact(axis)
        # Carrier angular displacement contributes lateral tread velocity even
        # if the wheel centre is moving along its rolling direction.
        abad_step = end_q[:, 0] - q[:, 0]
        hinge_step = (end_q[:, 1:] - q[:, 1:]).sum(axis=1)
        step_rotation = rotation[i + 1] @ rotation[i].T
        base_step = .5 * np.array([step_rotation[k, j] - step_rotation[j, k]
                                    for j, k in ((1, 2), (2, 0), (0, 1))])
        carrier_step = base_step + rotation[i, :, 0] * abad_step[:, None] + axis * hinge_step[:, None]
        drift = np.sum(np.cross(carrier_step, arm)[:, :2] * side, axis=1)
        offset = drift[:, None] * .5 * (side + end_side)
        guess[ground] = (xy[i] + .5 * dt * (start_v + end_v) - offset)[ground]
        xy[i + 1] = guess
        _, q, _, axis = geometry(i + 1, guess, clearance[i + 1])
    if causal and np.any(clearance[-1] > 0.):
        raise ValueError("Reference ends before the causal swing lands")
    return xy, clearance
