"""Differentiable finite fixture geometry in world coordinates."""

from typing import NamedTuple

import torch
import torch.nn.functional as F

SURFACES = 4  # ground, brace box, target cap, adjacent cap


class TerrainContext(NamedTuple):
    valid: torch.Tensor  # [batch, surface]
    wall_center: torch.Tensor
    frame: torch.Tensor  # columns: upslope, lateral, outward
    half_size: torch.Tensor
    caps: torch.Tensor  # unpressed front face centers [batch, 2, xyz]
    button: torch.Tensor  # [radius, half thickness, travel, trigger, spring, damping, mass]
    friction: torch.Tensor  # per surface, for foot collisions
    body_friction: torch.Tensor
    base_goal: torch.Tensor  # world xyz, wxyz
    support_goals: torch.Tensor  # two front sole locations
    leg: torch.Tensor
    physics_dt: torch.Tensor

    @property
    def mode(self):
        return self.valid[:, 1]

    @property
    def normal(self):
        return self.frame[..., 2]


class Geometry(NamedTuple):
    gap: torch.Tensor
    normal: torch.Tensor
    point: torch.Tensor
    relative_velocity: torch.Tensor
    valid: torch.Tensor
    friction: torch.Tensor


def _norm(x):
    return x.square().sum(-1, keepdim=True).clamp_min(1e-16).sqrt()


def _box(local, half):
    q = local.abs() - half
    outside = q.clamp_min(0)
    axis = F.one_hot(q.argmax(-1), 3)
    direction = torch.where(local >= 0, 1.0, -1.0)
    normal = torch.where((q > 0).any(-1, keepdim=True), outside / _norm(outside), axis)
    gap = _norm(outside).squeeze(-1) + q.amax(-1).clamp_max(0)
    return gap, normal * direction


def _cylinder(local, radius, half):
    radial = _norm(local[..., :2])
    q = torch.cat((radial - radius, local[..., 2:3].abs() - half), -1)
    outside = q.clamp_min(0)
    axis = F.one_hot(q.argmax(-1), 2)
    n = torch.where((q > 0).any(-1, keepdim=True), outside / _norm(outside), axis)
    xy = local[..., :2] / radial
    radial_fallback = local.new_tensor((1.0, 0.0))
    xy = torch.where(radial > 1e-7, xy, radial_fallback)
    normal = torch.cat((xy * n[..., :1], n[..., 1:] * torch.where(local[..., 2:] >= 0, 1, -1)), -1)
    return _norm(outside).squeeze(-1) + q.amax(-1).clamp_max(0), normal


def query_geometry(points, radii, context: TerrainContext, button):
    """Select the closest proxy sphere per body and surface.

    Points are [batch, body, proxy, xyz]. Results are [batch, surface, body].
    The sphere center is returned separately for rigid contact-point velocity.
    A body can simultaneously contact multiple surfaces.
    """
    frame = context.frame
    centers = (
        context.caps - (button[..., :1] + context.button[:, None, 1:2]) * context.normal[:, None]
    )
    origin = torch.cat((context.wall_center[:, None], centers), 1)
    relative = points[:, None] - origin[:, :, None, None]
    local = torch.einsum("bsmpi,bij->bsmpj", relative, frame)
    wall_dist, wall_normal = _box(local[:, 0], context.half_size[:, None, None])
    cap_dist, cap_normal = _cylinder(
        local[:, 1:],
        context.button[:, None, None, None, 0:1],
        context.button[:, None, None, None, 1:2],
    )
    g = torch.cat((points[:, None, ..., 2], wall_dist[:, None], cap_dist), 1)
    g = g - radii[None, None]
    n = torch.cat((wall_normal[:, None], cap_normal), 1)
    n = torch.einsum("bsmpj,bij->bsmpi", n, frame)
    up = points.new_tensor((0.0, 0.0, 1.0)).expand_as(points)
    n = torch.cat((up[:, None], n), 1)
    idx = g.argmin(-1, keepdim=True)
    gap = g.gather(-1, idx).squeeze(-1)
    idx3 = idx[..., None].expand(*idx.shape, 3)
    normal = n.gather(-2, idx3).squeeze(-2)
    center = points[:, None].expand_as(n).gather(-2, idx3).squeeze(-2)
    radius = radii.expand_as(g).gather(-1, idx).squeeze(-1)
    point = center - radius[..., None] * normal
    valid = context.valid[..., None].expand_as(gap)
    return gap, normal, point, valid


def terrain_table(env):
    """Build an immutable table from compiled MJCF and exact bank indices."""
    task, model = env.task, env.render_model
    bank = task.bank
    dtype, device = task.default.dtype, env.device
    n = 1 if bank is None else 1 + len(bank.keys)

    def constant(values):
        return torch.as_tensor(values, device=device, dtype=dtype).expand(n, -1).clone()

    valid = torch.zeros((n, SURFACES), dtype=torch.bool, device=device)
    valid[:, 0] = True
    frame = torch.eye(3, device=device).expand(n, -1, -1).clone()
    wall = constant([0, 0, 0])
    caps = wall[:, None].expand(-1, 2, -1).clone()
    half = constant([1, 1, 0.035])
    base = constant([0, 0, 0, 1, 0, 0, 0])
    support = wall[:, None].expand(-1, 2, -1).clone()
    leg = torch.zeros(n, dtype=torch.long, device=device)
    button = constant([0.0175, 0.004, 0.0035, 0.0025, 1000, 3, 0.035])
    floor = model.geom("terrain").friction[0]
    foot = model.geom("robot/FL_foot_collision").friction[0]
    friction = constant([foot, 0.0, 0.0, 0.0])
    body_friction = constant([floor, 0.0, 0.0, 0.0])
    if bank is not None:
        count = bank.caps.shape[1]
        valid[1:, 1 : 2 + count] = True
        frame[1:], wall[1:], caps[1:, :count] = bank.wall_matrix, bank.wall, bank.caps
        base[1:], support[1:], leg[1:] = bank.qpos[:, :7], bank.support, bank.legs
        half[:] = torch.as_tensor(model.geom("support_surface").size.copy(), device=device)
        slider = model.joint("button_0")
        cap = model.geom("cap_0")
        button[:] = button.new_tensor(
            [
                *cap.size[:2],
                slider.range[1],
                task.config["scene"]["trigger"],
                slider.stiffness.item(),
                model.dof_damping[slider.dofadr[0]],
                model.body("button_0").mass.item(),
            ]
        )
        for i, name in enumerate(["support_surface", *(f"cap_{j}" for j in range(count))], 1):
            friction[:, i] = body_friction[:, i] = model.geom(name).friction[0]
    dt = constant([model.opt.timestep])
    return TerrainContext(
        valid, wall, frame, half, caps, button, friction, body_friction, base, support, leg, dt
    )
