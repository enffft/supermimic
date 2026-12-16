"""Differentiable M1 wheel centers in the full base frame."""

from functools import lru_cache

import mujoco
import numpy as np
import torch

from supermimic.kinematics.rotations import quat_apply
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


def _wheel_chain(leg_q, leg_qd=None, coefficients=None):
    if coefficients is None:
        coefficients = _coefficients(leg_q.device, leg_q.dtype)
    origin, hip_x, lateral, upper, lower = coefficients
    abad, hip, knee = leg_q.unflatten(-1, (4, 3)).unbind(-1)
    angles = torch.stack((abad, hip, hip + knee), dim=-1)
    sin_abad, hip_sin, shin_sin = angles.sin().unbind(-1)
    cos_abad, hip_cos, shin_cos = angles.cos().unbind(-1)
    x = hip_x - upper * hip_sin - lower * shin_sin
    z = -upper * hip_cos - lower * shin_cos
    y_base = lateral * cos_abad - z * sin_abad
    z_base = lateral * sin_abad + z * cos_abad
    center = origin + torch.stack((x, y_base, z_base), dim=-1)
    if leg_qd is None:
        return center
    abad_rate, hip_rate, knee_rate = leg_qd.unflatten(-1, (4, 3)).unbind(-1)
    shin_rate = hip_rate + knee_rate
    x_rate = -upper * hip_cos * hip_rate - lower * shin_cos * shin_rate
    z_rate = upper * hip_sin * hip_rate + lower * shin_sin * shin_rate
    velocity = torch.stack((x_rate, -z_base * abad_rate - z_rate * sin_abad,
                            y_base * abad_rate + z_rate * cos_abad), dim=-1)
    axis = torch.stack((torch.zeros_like(abad), cos_abad, sin_abad), dim=-1)
    return center, velocity, axis, abad_rate


def wheel_position_fk(leg_q, *, coefficients=None):
    """Map [..., 12] to [..., 4, 3] wheel centers in FAR, FBL, RAR, RBL order."""
    return _wheel_chain(leg_q, coefficients=coefficients)


def wheel_tread(model):
    """Read [radius, half width, signed axial offset] for the actual scene cylinders."""
    geoms = [model.geom(f"robot/{link}_collision") for link in WHEEL_LINKS]
    if any(geom.type[0] != mujoco.mjtGeom.mjGEOM_CYLINDER or not np.allclose(geom.pos[[0, 2]], 0.)
           or not np.allclose(np.abs(geom.quat), [2**-.5, 2**-.5, 0., 0.], atol=1e-6) for geom in geoms):
        raise ValueError("Expected tread cylinders with an axial offset along each wheel hinge")
    ground = model.geom("terrain")
    if ground.type[0] != mujoco.mjtGeom.mjGEOM_PLANE or not np.allclose(ground.quat[1:3], 0.):
        raise ValueError("Wheel slip expects flat terrain with a vertical normal")
    return torch.tensor([[g.size[0], g.size[1], g.pos[1]] for g in geoms], dtype=torch.float64).T


def wheel_contact_kinematics(root, leg_q, leg_qd, tread, floor, *, coefficients=None):
    """Return base-frame centers, signed ground clearance and lateral contact speed in SI."""
    center, joint_velocity, axis_local, abad_rate = _wheel_chain(leg_q, leg_qd, coefficients)
    # Rotate all three sets of vectors together. The hip, knee and wheel spin
    # share the wheel axis and their angular contribution has zero projection
    # on that axis's horizontal projection at the tread support point.
    q = root[..., 3:7]
    vectors = torch.cat((center, joint_velocity, axis_local), dim=-2)
    offset, velocity, axis = quat_apply(q[..., None, :].expand(*vectors.shape[:-1], 4), vectors).split(4, dim=-2)
    vertical = axis[..., 2]
    horizontal = axis[..., :2].norm(dim=-1).clamp_min(1e-6)
    lateral = axis[..., :2] / horizontal[..., None]
    radius, half_width, axial_offset = tread.unbind(0)
    # Use the generator's interpolated support point when nearly flat across
    # the tread. The height below is still the exact lowest-cylinder height.
    axial = axial_offset - half_width * (vertical / .0035).clamp(-1., 1.)
    arm_z = axial * vertical - radius * horizontal
    omega = root[..., None, 10:13].expand_as(offset)
    fore = quat_apply(q, q.new_tensor((1., 0., 0.)).expand(*q.shape[:-1], 3))
    carrier_xy = omega[..., :2] + fore[..., None, :2] * abad_rate[..., None]
    center_velocity = root[..., None, 7:9] + torch.linalg.cross(omega, offset)[..., :2] + velocity[..., :2]
    # The arm's horizontal part is parallel to lateral. Its cross product
    # with carrier angular velocity has zero component along lateral.
    tangent = torch.stack((-lateral[..., 1], lateral[..., 0]), dim=-1)
    slip = (center_velocity * lateral).sum(-1) + arm_z * (carrier_xy * tangent).sum(-1)
    clearance = root[..., 2, None] + offset[..., 2] + axial_offset * vertical - radius * horizontal - half_width * vertical.abs() - floor
    return center, clearance, slip


def wheel_soft_contact(clearance, height, softness):
    return ((height - clearance) / softness).sigmoid()
