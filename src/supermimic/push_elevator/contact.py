"""Go2 collision proxies, rigid contact Jacobians and bounded contact forces."""

from typing import NamedTuple

import torch
import torch.nn.functional as F

from supermimic.kinematics.rotations import quat_apply, quat_from_rotvec, quat_mul

from .terrain import Geometry, query_geometry

LEGS = ("FL", "FR", "RL", "RR")
PROXY_GEOMS = tuple(
    f"robot/{leg}_{segment}_collision" for segment in ("foot", "thigh", "calf") for leg in LEGS
) + ("robot/base_collision",)


class KinematicState(NamedTuple):
    centers: torch.Tensor
    radii: torch.Tensor
    joint_origins: torch.Tensor
    joint_axes: torch.Tensor
    ancestor: torch.Tensor


def fk(state):
    """Go2 StateSpec37, with 3 spheres per main non-foot geom.

    Each middle proxy matches the MJCF geom center, including the true feet.
    Thin cylinders/boxes use a sphere union along their long axis.
    """
    b = state.shape[0]
    q = state[:, 7:19].reshape(b, 4, 3)
    root = state[:, None, 3:7]
    offsets = state.new_tensor(
        ((0.1934, 0.0465, 0), (0.1934, -0.0465, 0), (-0.1934, 0.0465, 0), (-0.1934, -0.0465, 0))
    )
    hip = state[:, None, :3] + quat_apply(root.expand(-1, 4, -1), offsets.expand(b, -1, -1))
    x, y = state.new_tensor(((1, 0, 0), (0, 1, 0)))
    hip_quat = quat_mul(root, quat_from_rotvec(q[..., 0:1] * x))
    thigh_quat = quat_mul(hip_quat, quat_from_rotvec(q[..., 1:2] * y))
    calf_quat = quat_mul(thigh_quat, quat_from_rotvec(q[..., 2:3] * y))
    thigh_offset = state.new_tensor(
        ((0, 0.0955, 0), (0, -0.0955, 0), (0, 0.0955, 0), (0, -0.0955, 0))
    )
    thigh = hip + quat_apply(hip_quat, thigh_offset.expand(b, -1, -1))
    knee = thigh + quat_apply(thigh_quat, state.new_tensor((0, 0, -0.213)).expand(b, 4, 3))
    origins = torch.stack((hip, thigh, knee), 2).flatten(1, 2)
    axes = torch.stack(
        (
            quat_apply(root.expand(-1, 4, -1), x.expand(b, 4, 3)),
            quat_apply(hip_quat, y.expand(b, 4, 3)),
            quat_apply(thigh_quat, y.expand(b, 4, 3)),
        ),
        2,
    ).flatten(1, 2)
    calf_x = state.new_tensor((0.008, 0.010, 0.010, 0.010))
    offsets = state.new_tensor((-0.045, 0.0, 0.045))
    calf_center = torch.stack((calf_x, calf_x * 0, calf_x * 0 - 0.06), -1)
    calf_tilt = state.new_tensor((0.210, 0.200, 0.200, 0.200))
    calf_axis = torch.stack((-calf_tilt.sin(), calf_tilt * 0, calf_tilt.cos()), -1)
    local_calf = calf_center[:, None] + calf_axis[:, None] * offsets[None, :, None]
    local_thigh = state.new_tensor(((0, 0, -0.1455), (0, 0, -0.1065), (0, 0, -0.0675)))
    local_base = state.new_tensor(((-0.135, 0, 0), (0, 0, 0), (0.135, 0, 0)))
    local_foot = state.new_tensor((-0.002, 0, -0.213))
    foot = knee + quat_apply(calf_quat, local_foot.expand(b, 4, 3))
    thigh_points = thigh[:, :, None] + quat_apply(
        thigh_quat[:, :, None].expand(-1, -1, 3, -1), local_thigh.expand(b, 4, -1, -1)
    )
    calf_points = knee[:, :, None] + quat_apply(
        calf_quat[:, :, None].expand(-1, -1, 3, -1), local_calf.expand(b, -1, -1, -1)
    )
    base_points = state[:, None, None, :3] + quat_apply(
        root[:, :, None].expand(-1, -1, 3, -1), local_base.expand(b, 1, -1, -1)
    )
    centers = torch.cat(
        (foot[:, :, None].expand(-1, -1, 3, -1), thigh_points, calf_points, base_points), 1
    )
    radii = state.new_tensor((0.022,) * 4 + (0.018,) * 4 + (0.012, 0.013, 0.013, 0.013, 0.057))
    j = torch.arange(12, device=state.device)
    leg = torch.arange(13, device=state.device) % 4
    depth = torch.tensor([3] * 4 + [2] * 4 + [3] * 4 + [0], device=state.device)
    ancestor = (leg[:, None] == j // 3) & (j % 3 < depth[:, None])
    return KinematicState(centers, radii[:, None].expand(-1, 3), origins, axes, ancestor)


def point_jacobian(state, kin, point):
    """Translation Jacobian for [v_world, omega_body, joint rates]."""
    lever = point[..., None, :] - kin.joint_origins[:, None, None]
    joints = torch.cross(kin.joint_axes[:, None, None].expand_as(lever), lever, dim=-1)
    joints = joints * kin.ancestor[None, None, ..., None]
    eye = torch.eye(3, device=state.device, dtype=state.dtype)
    base_axes = quat_apply(
        state[:, None, 3:7].expand(-1, 3, -1), eye.expand(state.shape[0], -1, -1)
    )
    root_lever = point[..., None, :] - state[:, None, None, None, :3]
    angular = torch.cross(
        base_axes[:, None, None].expand(*point.shape[:-1], 3, 3),
        root_lever.expand(*point.shape[:-1], 3, 3),
        dim=-1,
    )
    return torch.cat((eye.expand_as(angular), angular, joints), dim=-2).transpose(-2, -1)


def query(state, context, button):
    kin = fk(state)
    gap, normal, point, valid = query_geometry(kin.centers, kin.radii, context, button)
    jacobian = point_jacobian(state, kin, point)
    velocity = torch.einsum("bscij,bj->bsci", jacobian, state[:, 19:])
    zeros = torch.zeros_like(button[..., 1])
    fixture_velocity = torch.cat((zeros, -button[..., 1]), -1)
    relative_velocity = velocity - fixture_velocity[..., None, None] * context.normal[:, None, None]
    friction = torch.cat(
        (
            context.friction[..., None].expand_as(gap[..., :4]),
            context.body_friction[..., None].expand_as(gap[..., 4:]),
        ),
        -1,
    )
    return Geometry(gap, normal, point, relative_velocity, valid, friction), jacobian


def bounded_contact(raw, geometry, *, scale=80.0, skin=0.008, softness=0.004):
    """Coulomb cone with tangents in each contact's local plane."""
    n = geometry.normal
    valid = geometry.valid.to(n.dtype)
    gate = torch.sigmoid((skin - geometry.gap) / softness) * valid
    probability = gate * raw[..., 0].sigmoid()
    normal_load = probability * F.softplus(raw[..., 1]) * scale
    tangent_param = raw[..., 2:]
    projected = tangent_param - (tangent_param * n).sum(-1, keepdim=True) * n
    tangent = projected / (1 + projected.square().sum(-1, keepdim=True)).sqrt()
    force = normal_load[..., None] * (n + geometry.friction[..., None] * tangent)
    return probability, force
