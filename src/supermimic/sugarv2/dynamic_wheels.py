"""Differentiable M1 wheel centers in the full base frame."""

from functools import lru_cache

import torch

from supermimic.robots.spec import M1_LEG_JOINTS
from supermimic.sugarv2.ball_teacher import WHEELS

LEG_INDICES = tuple(i for i in range(len(M1_LEG_JOINTS)) if i not in WHEELS)
WHEEL_LINKS = tuple(M1_LEG_JOINTS[i].replace("_JOINT", "_LINK") for i in WHEELS)


@lru_cache(maxsize=1)
def wheel_geometry():
    from tools.ball_collection.kinematics import leg_chain_offsets
    from tools.ball_collection.robot_description import robot_description
    from tools.motion_generation.m1_kinematics import URDFModel

    spec = robot_description()
    if spec.leg_joints != tuple(M1_LEG_JOINTS[i] for i in LEG_INDICES) or spec.wheel_links != WHEEL_LINKS:
        raise ValueError("M1 reference and Teacher leg orders differ")
    offsets = torch.from_numpy(leg_chain_offsets(URDFModel(spec.urdf), spec))
    return (offsets[:, 0], offsets[:, 1, 0], offsets[:, 1:, 1].sum(-1),
            -offsets[:, 2, 2], -offsets[:, 3, 2])


@lru_cache(maxsize=8)
def _coefficients(device, dtype):
    return tuple(value.to(device=device, dtype=dtype) for value in wheel_geometry())


def wheel_position_fk(leg_q):
    """Map [..., 12] joint angles to [..., 4, 3] wheel link origins in FAR, FBL, RAR, RBL order."""
    origin, hip_x, lateral, upper, lower = _coefficients(leg_q.device, leg_q.dtype)
    abad, hip, knee = leg_q.unflatten(-1, (4, 3)).unbind(-1)
    angles = torch.stack((abad, hip, hip + knee), dim=-1)
    sin_abad, hip_sin, shin_sin = angles.sin().unbind(-1)
    cos_abad, hip_cos, shin_cos = angles.cos().unbind(-1)
    x = hip_x - upper * hip_sin - lower * shin_sin
    z = -upper * hip_cos - lower * shin_cos
    return origin + torch.stack((x, lateral * cos_abad - z * sin_abad,
                                 lateral * sin_abad + z * cos_abad), dim=-1)
