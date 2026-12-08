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


def integrate(values, dt):
    steps = (values[:-1] + values[1:]) * (dt / 2)
    return np.concatenate([np.zeros_like(values[:1]), np.cumsum(steps, axis=0)])
