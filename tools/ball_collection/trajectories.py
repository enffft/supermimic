"""Sampling common 50 Hz position, derivative and orientation references."""

import numpy as np
from scipy.spatial.transform import Rotation


def quintic_hermite(start, end, v_start, v_end, a_start, a_end, duration, u, order=0):
    """Go2w swing polynomial and its physical-time derivatives."""
    start, end, v_start, v_end, a_start, a_end = map(
        np.asarray, (start, end, v_start, v_end, a_start, a_end))
    u = np.asarray(u)[(...,) + (None,) * start.ndim]
    c0 = start
    c1 = duration * v_start
    c2 = .5 * duration**2 * a_start
    dp, dv, da = end - c0 - c1 - c2, duration * v_end - c1 - 2 * c2, duration**2 * a_end - 2 * c2
    c3 = 10 * dp - 4 * dv + .5 * da
    c4 = -15 * dp + 7 * dv - da
    c5 = 6 * dp - 3 * dv + .5 * da
    if order == 0:
        return c0 + u * (c1 + u * (c2 + u * (c3 + u * (c4 + u * c5))))
    if order == 1:
        return (c1 + u * (2 * c2 + u * (3 * c3 + u * (4 * c4 + u * 5 * c5)))) / duration
    if order == 2:
        return (2 * c2 + u * (6 * c3 + u * (12 * c4 + u * 20 * c5))) / duration**2
    raise ValueError("Supported derivatives are 0, 1 and 2")


def smootherstep(u):
    u = np.asarray(u).clip(0, 1)
    return u**3 * (10 + u * (-15 + 6 * u))


def swing_bump(u):
    """Unit clearance with zero velocity and acceleration at both contacts."""
    return 64 * np.asarray(u)**3 * (1 - np.asarray(u))**3


def unwrap_near(angle, previous):
    return previous + (angle - previous + np.pi) % (2 * np.pi) - np.pi


def derivative(array, dt):
    return np.gradient(array, dt, axis=0, edge_order=2)


def angular_velocity(rotation, dt):
    """World angular velocity from the skew part of dR/dt times R transpose."""
    skew = derivative(rotation, dt) @ rotation.swapaxes(-1, -2)
    skew = (skew - skew.swapaxes(-1, -2)) / 2
    return skew[:, [2, 0, 1], [1, 2, 0]]


def stationary_target_approach(base, rotation, velocity, acceleration, omega, alpha,
                               carry, goal, dt, *, edge_lift_m=0.):
    """Sample a body-frame approach ending at a stationary world pose."""
    start_position, start_rotation = carry
    goal_world, goal_rotation = goal
    to_body = rotation[-1].T
    position = to_body @ (goal_world - base[-1])
    w, dw = to_body @ omega[-1], to_body @ alpha[-1]
    v = -to_body @ velocity[-1] - np.cross(w, position)
    a = (-to_body @ acceleration[-1] - 2 * np.cross(w, v) - np.cross(dw, position)
         - np.cross(w, np.cross(w, position)))
    duration = (len(base) - 1) * dt
    u = np.linspace(0, 1, len(base))
    local = quintic_hermite(start_position, position, 0., v, 0., a, duration, u)
    if v[0] < 0. and position[0] > start_position[0]:
        # A moving chassis needs a small, smooth reversal on the body
        # forward axis to keep the TCP still at contact. Place the single
        # turning point by integrating a cubic velocity from 0 to v[0].
        # The rest of the reach and the tool rotation span the full window.
        braking_time = min(.50, duration / 2)
        reach_time = duration - braking_time
        turning_x = position[0] - .5 * braking_time * v[0] + braking_time**2 * a[0] / 12
        time = duration * u
        reach = time <= reach_time
        local[reach, 0] = quintic_hermite(
            start_position[0], turning_x, 0., 0., 0., 0., reach_time, time[reach] / reach_time)
        local[~reach, 0] = quintic_hermite(
            turning_x, position[0], 0., v[0], 0., a[0], braking_time,
            (time[~reach] - reach_time) / braking_time)

    if edge_lift_m:
        # A table lip is crossed while raised. The vertical offset and its
        # first two derivatives vanish at both interaction boundaries.
        elevation = edge_lift_m * smootherstep(u / .54) * smootherstep((1 - u) / .29)
        local += rotation[:, 2, :] * elevation[:, None]

    # Progress is spread across the whole window. At u=1, its first
    # two derivatives vanish and the tool orientation is world-fixed.
    carried = rotation @ start_rotation
    delta = Rotation.from_matrix(goal_rotation @ carried.swapaxes(-1, -2)).as_rotvec()
    axes = Rotation.from_rotvec(smootherstep(u)[:, None] * delta).as_matrix() @ carried
    return local, rotation.swapaxes(-1, -2) @ axes


def integrate(values, dt):
    steps = (values[:-1] + values[1:]) * (dt / 2)
    return np.concatenate([np.zeros_like(values[:1]), np.cumsum(steps, axis=0)])
