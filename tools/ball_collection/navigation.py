"""Bounded SE(2) connections between manipulation windows."""

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from .base_trajectory import speed_profile
from .trajectories import derivative, quintic_hermite, smootherstep, unwrap_near


def heading(yaw):
    return np.array([np.cos(yaw), np.sin(yaw)])


def forward_runway(start, end, yaw, minimum=.16):
    """Check whether the next straight segment can enter the grasp heading."""
    axis = heading(yaw)
    delta = np.asarray(end) - start
    lateral = np.array([-axis[1], axis[0]])
    return delta @ axis >= minimum and abs(delta @ lateral) < 1e-6


def curve(start, end, enter, leave, u):
    """Septic position and tangent with straight jets at both junctions."""
    displacement = end - start
    length = np.linalg.norm(displacement)
    a, b = length * enter, length * leave
    # The position residual basis has zero first through third endpoint derivatives.
    t = u[:, None]
    step = t**4 * (35 + t * (-84 + t * (70 - 20 * t)))
    back = (1 - t)**4
    correction = t**4 * (1 - t) * (15 - 24 * t + 10 * t**2)
    # Integral constraints of the endpoint tangent bases give the same
    # position at u=1 for any choice of entering and leaving directions.
    pos = (1 - step) * start + step * end + a * (t * back * (1 + 4 * t + 10 * t**2)) - b * correction
    step_d = 140 * t**3 * (1 - t)**3
    # d/du of the initial tangent basis and its reflection.
    first = (1 - t)**3 * (1 + 3 * t + 6 * t**2 - 70 * t**3)
    last = t**3 * (1 + 3 * (1 - t) + 6 * (1 - t)**2 - 70 * (1 - t)**3)
    tangent = displacement * step_d + a * first + b * last
    return pos, tangent


def clear_path(points, obstacles):
    start = points[:-1]
    chord = np.diff(points, axis=0)
    squared = np.maximum(np.sum(chord**2, axis=1), 1e-12)
    for center, radius in obstacles:
        fraction = np.clip(np.sum((center - start) * chord, axis=1) / squared, 0., 1.)
        if np.any(np.linalg.norm(start + fraction[:, None] * chord - center, axis=1) < radius):
            return False
    return True


def connection(start, end, entry_yaw, exit_yaw, initial_speed, terminal_speed,
               obstacles, motion, navigation, direction):
    """Select a frame-aligned route with common velocity and acceleration at knots."""
    dt = motion["dt"]
    combined = navigation["mode"] == "combined_motion"
    forward_limit = motion["travel_speed"] if direction > 0 else navigation.get("max_reverse_speed", .45)
    lateral_limit = navigation.get("max_lateral_speed", .10)
    yaw_limit = motion["turn_rate"]
    offset = end - start
    distance = np.linalg.norm(offset)
    if distance < .025:
        return None
    along = offset / distance
    side = np.array([-along[1], along[0]])
    enter, leave = direction * heading(entry_yaw), direction * heading(exit_yaw)
    # Projected progress excludes loops and cusp-shaped candidates.
    if min(enter @ along, leave @ along) < -.25:
        return None
    routes = [[start, end]]
    for shift in (.24, -.24, .50, -.50, .85, -.85):
        routes.append([start, (start + end) / 2 + shift * side, end])
    for center, radius in obstacles:
        for angle in np.arange(8) * np.pi / 4:
            detour = center + (radius + .19) * heading(angle)
            if min(np.linalg.norm(detour - start), np.linalg.norm(end - detour)) > .25:
                routes.append([start, detour, end])

    def geometry(a, b, h0, h1, progress):
        pos, tangent = curve(a, b, h0, h1, progress)
        tangent_yaw = np.unwrap(np.arctan2(direction * tangent[:, 1], direction * tangent[:, 0]))
        # A bounded yaw offset in the middle lets the body follow turns with
        # simultaneous fore/aft and lateral motion. Endpoint jets are preserved.
        if combined and navigation.get("allow_lateral_motion", True):
            angle = np.clip(tangent_yaw[-1] - tangent_yaw[0], -.25, .25)
            tangent_yaw -= angle * 64 * progress**3 * (1 - progress)**3
        return pos, tangent_yaw, tangent

    best = None
    grid = np.linspace(0., 1., 101)
    for route in routes:
        chords = np.diff(route, axis=0)
        lengths = np.linalg.norm(chords, axis=1)
        if lengths.sum() > distance + .95 or lengths.min() < .025:
            continue
        chord_axes = chords / lengths[:, None]
        mid = chord_axes[:-1] + chord_axes[1:]
        if len(mid) and np.linalg.norm(mid[0]) < .3:
            continue
        axes = np.vstack([enter, mid / np.linalg.norm(mid, axis=1, keepdims=True), leave])
        limits = []
        for i, length in enumerate(lengths):
            xy, yaw, tangent = geometry(route[i], route[i + 1], axes[i], axes[i + 1], grid)
            if not clear_path(xy, obstacles) or np.min(tangent @ chord_axes[i]) < .08 * length:
                break
            metric = np.linalg.norm(tangent, axis=1) / length
            yaw_s = derivative(yaw, length / (len(grid) - 1))
            tangent_yaw = np.unwrap(np.arctan2(direction * tangent[:, 1], direction * tangent[:, 0]))
            slip_angle = tangent_yaw - yaw
            ellipsoid = np.sqrt((metric * np.cos(slip_angle) / forward_limit)**2
                                + (metric * np.sin(slip_angle) / lateral_limit)**2
                                + (yaw_s / yaw_limit)**2)
            limits.append(.99 / ellipsoid.max())
        if len(limits) != len(lengths):
            continue
        # Interior knots carry a common world velocity. Curvature is zero at
        # each knot, and the scalar S-curve has zero endpoint acceleration.
        speed = [abs(initial_speed), *(.75 * min(a, b) for a, b in zip(limits, limits[1:])),
                 abs(terminal_speed)]
        if any(max(speed[i:i + 2]) > limit for i, limit in enumerate(limits)):
            continue
        pieces = []
        previous_yaw = entry_yaw
        for i, (length, limit) in enumerate(zip(lengths, limits)):
            try:
                progress, _, _ = speed_profile(length, speed[i], speed[i + 1], limit,
                                               motion["travel_acceleration"], motion["travel_jerk"], dt)
            except ValueError:
                break
            xy, yaw, _ = geometry(route[i], route[i + 1], axes[i], axes[i + 1], progress / length)
            yaw += unwrap_near(yaw[0], previous_yaw) - yaw[0]
            previous_yaw = yaw[-1]
            pieces.append(np.c_[xy, yaw])
        if len(pieces) == len(lengths):
            samples = np.concatenate([pieces[0], *(piece[1:] for piece in pieces[1:])])
            if best is None or len(samples) < len(best):
                best = samples
    return best


def moving_turn(start, end, entry_yaw, exit_yaw, initial_speed, terminal_speed,
                obstacles, motion, navigation):
    """Synchronize a direction change with translation, within the twist envelope."""
    delta = end - start
    distance = np.linalg.norm(delta)
    if distance < .18 or not navigation.get("allow_moving_turn", True):
        return None
    course = delta / distance
    exit_yaw = unwrap_near(exit_yaw, entry_yaw)
    angle = exit_yaw - entry_yaw
    v0, v1 = initial_speed * heading(entry_yaw), terminal_speed * heading(exit_yaw)
    dt = motion["dt"]
    u = np.linspace(0., 1., 101)
    yaw_limit = motion["turn_rate"]
    yaw_time = 1.875 * abs(angle) / yaw_limit
    if abs(angle) > 1e-6:
        turn, turn_rate, _ = speed_profile(abs(angle), 0., 0., yaw_limit, .45, 2.5, dt)
        turn_time = (len(turn) - 1) * dt
    else:
        turn_time = np.inf
    if turn_time < yaw_time:
        yaw_time = turn_time
        yaw_curve = CubicHermiteSpline(np.linspace(0., 1., len(turn)), np.sign(angle) * turn,
                                      np.sign(angle) * turn_time * turn_rate)
        yaw = entry_yaw + yaw_curve(u)
        yaw_u = yaw_curve(u, 1)
    else:
        def yaw_curve(x):
            return smootherstep(x) * angle
        yaw = entry_yaw + yaw_curve(u)
        yaw_u = 30 * u**2 * (1 - u)**2 * angle
    basis = np.array([np.cos(yaw), np.sin(yaw)]).T
    minimum = max(.65, yaw_time, distance / motion["travel_speed"])
    for duration in np.arange(minimum, max(minimum + 1, 18.), .15):
        duration = np.ceil(duration / dt) * dt
        pos = quintic_hermite(start, end, v0, v1, 0., 0., duration, u)
        vel = quintic_hermite(start, end, v0, v1, 0., 0., duration, u, 1)
        if np.min(vel @ course) < -.015:
            continue
        forward = np.sum(vel * basis, axis=1)
        lateral = vel[:, 1] * basis[:, 0] - vel[:, 0] * basis[:, 1]
        limit = np.where(forward > 0, motion["travel_speed"], navigation.get("max_reverse_speed", .45))
        lateral_limit = navigation.get("max_lateral_speed", .10) if navigation.get("allow_lateral_motion", True) else .005
        twist = (forward / limit)**2 + (lateral / lateral_limit)**2 + (yaw_u / duration / motion["turn_rate"])**2
        if twist.max() > 1.:
            continue
        acceleration = quintic_hermite(start, end, v0, v1, 0., 0., duration, u, 2)
        if abs(acceleration).max() > motion["travel_acceleration"] or not clear_path(pos, obstacles):
            continue
        if abs(derivative(acceleration, duration / (len(u) - 1))).max() > motion["travel_jerk"]:
            continue
        frames = round(duration / dt)
        u = np.linspace(0., 1., frames + 1)
        pos = quintic_hermite(start, end, v0, v1, 0., 0., duration, u)
        return np.c_[pos, entry_yaw + yaw_curve(u)]
    return None
