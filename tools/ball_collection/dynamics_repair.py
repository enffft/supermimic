"""Bounded roll candidates for diagonal support, followed by complete re-synthesis."""

import numpy as np
from scipy.spatial.transform import Rotation

from .analysis import intervals
from .trajectories import smootherstep


def roll_candidate(reference, clip, diagnostics, summary, dt, max_degrees):
    """Use the signed support-axis residual and approximate static roll sensitivity."""
    base = reference["base_pos"]
    rotation = reference["base_rotation"]
    locked = clip["contact_locked"]
    mask = clip["contact_mask"]
    residual = diagnostics["diagonal_axis_moment_residual"]
    relative_com = diagnostics["com_pos"] - base
    com_shift_per_rad = np.cross(rotation[:, :, 0], relative_com)
    net_force = diagnostics["contact_force_world"].sum(axis=1)
    moment_per_rad = np.cross(com_shift_per_rad, net_force)
    roll = np.zeros(len(base))
    blend = round(.26 / dt)
    limit = np.deg2rad(max_degrees)
    for start, end in intervals(mask.sum(axis=1) == 2):
        sl = slice(start, end)
        first, second = np.flatnonzero(mask[start])
        axis = clip["contact_point"][sl, second] - clip["contact_point"][sl, first]
        axis /= np.linalg.norm(axis, axis=1)[:, None]
        gain = np.median(np.sum(axis * moment_per_rad[sl], axis=1))
        moment = np.median(residual[sl])
        if abs(gain) < 1. or abs(moment) <= summary["moment_tolerance_nm"]:
            continue
        left, right = max(0, start - blend), min(len(base), end + blend)
        if locked[left:right].any():
            continue
        frame = np.arange(left, right)
        envelope = smootherstep(np.minimum((frame - left) / max(1, start - left),
                                           (right - 1 - frame) / max(1, right - end)))
        roll[frame] += np.clip(-moment / gain, -limit, limit) * envelope
    roll = np.clip(roll, -limit, limit)
    candidate = reference.copy()
    local_delta = Rotation.from_rotvec(np.c_[roll, roll * 0., roll * 0.]).as_matrix()
    weight = reference["tcp_body_weight"]
    tcp_delta = Rotation.from_rotvec(rotation[:, :, 0] * (roll * weight)[:, None]).as_matrix()
    candidate["base_rotation"] = rotation @ local_delta
    candidate["base_rpy"] = reference["base_rpy"].copy()
    candidate["base_rpy"][:, 0] += roll
    candidate["ee_position"] = base + (tcp_delta @ (reference["ee_position"] - base)[..., None])[..., 0]
    candidate["ee_rotation"] = tcp_delta @ reference["ee_rotation"]
    return candidate
