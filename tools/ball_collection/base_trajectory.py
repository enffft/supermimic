"""Frame-aligned path parameterization with bounded acceleration and jerk."""

import numpy as np
from scipy.optimize import brentq

from .trajectories import smootherstep


def speed_profile(distance, initial, terminal, maximum, acceleration, jerk, dt):
    """Sample a forward path with smooth speed ramps and an optional cruise.

    The primitive of smootherstep gives exact path distance. Quantizing only
    the full duration and resolving the peak preserves the required endpoint.
    """
    if distance <= 0 or not 0 <= min(initial, terminal) <= max(initial, terminal) <= maximum:
        raise ValueError("Invalid distance or boundary speed")

    def ramp_time(delta):
        return max(1.875 * delta / acceleration, np.sqrt((10 / np.sqrt(3)) * delta / jerk))

    def ramps(peak):
        return ramp_time(peak - initial), ramp_time(peak - terminal)

    def ramp_distance(peak):
        first, last = ramps(peak)
        return .5 * ((initial + peak) * first + (terminal + peak) * last)

    low = max(initial, terminal)
    if ramp_distance(low) > distance + 1e-10:
        raise ValueError("Path too short to reach its prescribed boundary speeds")
    peak = maximum if ramp_distance(maximum) <= distance else brentq(
        lambda speed: ramp_distance(speed) - distance, low, maximum)
    first, last = ramps(peak)
    cruise = max(0., (distance - ramp_distance(peak)) / peak)
    frames = max(1, int(np.ceil((first + cruise + last) / dt - 1e-10)))
    duration = frames * dt

    def covered(speed):
        t0, t1 = ramps(speed)
        return speed * duration - .5 * ((speed - initial) * t0 + (speed - terminal) * t1)

    # For an exact boundary-speed-only ramp, a few milliseconds of rounding
    # can require stretching that ramp rather than lowering its peak.
    if covered(low) > distance:
        if initial == terminal:
            raise ValueError("Path too short to sustain the selected boundary speed")
        peak = low
        first, last = ramps(peak)
        ramp = 2 * (peak * duration - distance) / abs(initial - terminal)
        if initial < terminal:
            first = ramp
        else:
            last = ramp
    else:
        peak = brentq(lambda speed: covered(speed) - distance, low, peak + 1e-13)
        first, last = ramps(peak)
    cruise = max(0., duration - first - last)
    t = np.arange(frames + 1) * dt

    def sample(delta, elapsed, length):
        if length == 0:
            return np.zeros_like(t), np.zeros_like(t), np.zeros_like(t)
        u = np.clip(elapsed / length, 0, 1)
        primitive = u**4 * (2.5 + u * (-3 + u))
        return (delta * (length * primitive + np.maximum(elapsed - length, 0)),
                delta * smootherstep(u), delta * 30 * u**2 * (1 - u)**2 / length)

    a = sample(peak - initial, t, first)
    b = sample(terminal - peak, t - first - cruise, last)
    position = initial * t + a[0] + b[0]
    speed = initial + a[1] + b[1]
    position[-1] = distance
    speed[-1] = terminal
    return position, speed, a[2] + b[2]
