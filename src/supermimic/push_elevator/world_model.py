"""Terrain-conditioned StateSpec37 dynamics with a generalized impulse path."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from supermimic.kinematics.rotations import heading_quat, quat_apply_inverse
from supermimic.world_model.normalization import WorldModelNormalizer
from supermimic.world_model.state_spec import StateSpec, StateSpecCfg

from .button_dynamics import integrate_button
from .contact import PROXY_GEOMS, bounded_contact, query
from .terrain import SURFACES

CANDIDATES = SURFACES * len(PROXY_GEOMS)
CONTACT_WIDTH = 9
FORCE_SCALE = 80.0


class Prediction(NamedTuple):
    state: torch.Tensor
    button: torch.Tensor
    peak: torch.Tensor
    probability: torch.Tensor
    force: torch.Tensor
    normal: torch.Tensor
    gap: torch.Tensor


class ImpulseWorldModel(nn.Module):
    def __init__(self, device, dt, hidden=(1024, 1024, 1024), rank=4):
        super().__init__()
        self.spec = StateSpec(StateSpecCfg(dt=dt, num_joints=12), device)
        self.rank = rank
        # Canonical State37, 2x joint target, 2x button D/V, Context16,
        # physical dt, normalized spring, damping, mass, and button travel.
        dim = 37 + 24 + 4 + 16 + 5 + CONTACT_WIDTH * CANDIDATES
        self.norm = WorldModelNormalizer(dim, 36, min_std=0.12)
        layers = []
        for width in hidden:
            layers.extend((nn.Linear(dim, width), nn.LayerNorm(width), nn.SiLU()))
            dim = width
        self.trunk = nn.Sequential(*layers)
        self.free = nn.Linear(dim, 36)
        self.force = nn.Linear(dim, CANDIDATES * 5)
        self.response = nn.Linear(dim, 18 + 2 * 18 * rank)
        nn.init.zeros_(self.free.weight)
        nn.init.zeros_(self.free.bias)
        nn.init.normal_(self.response.weight, std=0.002)
        nn.init.zeros_(self.response.bias)
        with torch.no_grad():
            self.force.bias.view(-1, 5)[:, :2].fill_(-1.0)
        self.register_buffer("impulse_scale", torch.tensor([3.0] * 3 + [0.4] * 3 + [0.35] * 12))
        self.to(device)

    def features(self, state, target, previous_target, button, physical, terrain, geo):
        batch = state.shape[0]
        quat = state[:, None, None, 3:7].expand(*geo.normal.shape[:-1], -1)
        normal = quat_apply_inverse(quat, geo.normal)
        relative = quat_apply_inverse(quat, geo.relative_velocity)
        geo_feat = torch.cat(
            (
                geo.gap.clamp(-0.12, 0.5)[..., None] / 0.1,
                normal,
                relative / 3.0,
                geo.valid[..., None],
                geo.friction[..., None],
            ),
            -1,
        )
        geo_feat = (geo_feat * geo.valid[..., None]).flatten(1)
        travel = terrain.button[:, 2:3]
        slide = torch.stack((button[..., 0] / travel, button[..., 1] / 0.2), -1)
        slide = (slide * terrain.valid[:, 2:, None]).reshape(batch, -1)
        button_params = terrain.button[:, [4, 5, 6, 2]] / state.new_tensor((1000, 3, 0.035, 0.0035))
        return torch.cat(
            (
                self.spec.canonical(state),
                target,
                previous_target,
                slide,
                self.spec.normalize_xi(physical),
                terrain.physics_dt / 0.005,
                button_params * terrain.mode[:, None],
                geo_feat,
            ),
            -1,
        )

    @torch.no_grad()
    def observe_real(self, transition, terrain):
        s, b = transition["state"], transition["button"]
        geo, _ = query(s, terrain, b)
        features = self.features(
            s,
            transition["target"],
            transition["previous_target"],
            b,
            transition["physical"],
            terrain,
            geo,
        )
        self.norm.update_real(features, self.spec.delta_target(s, transition["next_state"]))

    def forward(self, state, target, previous_target, button, physical, terrain):
        geo, jacobian = query(state, terrain, button)
        inputs = self.features(state, target, previous_target, button, physical, terrain, geo)
        representation = self.trunk(self.norm.input.normalize(inputs).clamp(-12.0, 12.0))
        raw = self.force(representation).reshape(state.shape[0], SURFACES, len(PROXY_GEOMS), 5)
        probability, force = bounded_contact(raw, geo, scale=FORCE_SCALE)
        wrench = torch.einsum("bscij,bsci->bj", jacobian, force)
        heading = heading_quat(state[:, 3:7])
        wrench = torch.cat((quat_apply_inverse(heading, wrench[:, :3]), wrench[:, 3:]), -1)
        impulse = self.spec.dt * wrench / self.impulse_scale
        diagonal, left, right = self.response(representation).split(
            (18, 18 * self.rank, 18 * self.rank), -1
        )
        left, right = (x.tanh().reshape(-1, 18, self.rank) for x in (left, right))
        coupled = torch.einsum("bir,bjr,bj->bi", left, right, impulse) / self.rank
        response = (0.15 + 0.15 * diagonal.tanh()) * impulse + 0.15 * coupled
        delta = self.norm.delta.denormalize(self.free(representation)) + F.pad(response, (0, 18))
        following = self.spec.integrate(state, delta)
        next_button, peak = integrate_button(button, force, terrain, self.spec.dt)
        return Prediction(following, next_button, peak, probability, force, geo.normal, geo.gap)

    def errors(self, prediction, window, t, terrain):
        true = window["next_state"][:, t]
        robot = self.spec.normalized_sq_error(prediction.state, true)
        reference = window["force"][:, t]
        hit = window["found"][:, t] & (reference.norm(dim=-1) >= 0.1)
        observed = terrain.valid[:, :, None].expand_as(hit)
        denom = observed.sum((1, 2)).clamp_min(1)
        pred = prediction.probability.clamp(1e-6, 1 - 1e-6)
        bce = F.binary_cross_entropy(pred, hit.float(), reduction="none") * torch.where(
            hit, 4.0, 1.0
        )
        contact = (bce * observed).sum((1, 2)) / denom
        residual = prediction.force - reference
        force_loss = (
            (residual / FORCE_SCALE).square().sum(-1) * observed * torch.where(hit, 3.0, 1.0)
        ).sum((1, 2)) / denom
        valid_button = terrain.valid[:, 2:]
        scale = torch.stack((terrain.button[:, 2], torch.full_like(robot, 0.2)), -1)[:, None]
        button_diff = prediction.button - window["next_button"][:, t]
        button_loss = ((button_diff / scale).square().sum(-1) * valid_button).sum(-1)
        peak_diff = prediction.peak - window["peak"][:, t]
        peak_loss = ((peak_diff / terrain.button[:, 2:3]).square() * valid_button).sum(-1)
        rows = torch.arange(true.shape[0], device=true.device)
        threshold = terrain.button[:, 3]
        contact_button = prediction.probability[rows, 2, terrain.leg]
        geometric_trigger = (
            (prediction.peak[:, 0] - threshold) / 0.00025
        ).sigmoid() * contact_button
        # The physical target is whether the slider crossed within the step.
        # Task-qualified success additionally depends on bracing and episode history.
        trigger_true = (window["peak"][:, t, 0] >= threshold) & terrain.mode
        event = (
            F.binary_cross_entropy(
                geometric_trigger.clamp(1e-6, 1 - 1e-6), trigger_true.float(), reduction="none"
            )
            * terrain.mode
        )
        event = event * torch.where(trigger_true, 6.0, 1.0)
        normal_error = (residual * prediction.normal).sum(-1)
        tangent_error = residual - normal_error[..., None] * prediction.normal
        loaded = (pred > 0.5) & observed
        last_hit = window["found"][:, max(0, t - 1)]
        switched = (last_hit != window["found"][:, t]) & observed
        return {
            "robot_state_loss": robot,
            "contact_loss": contact,
            "force_loss": force_loss,
            "button_loss": button_loss + peak_loss,
            "event_loss": event,
            "contact_tp": (loaded & hit).sum((1, 2)),
            "contact_fp": (loaded & ~hit).sum((1, 2)),
            "contact_fn": (~loaded & hit).sum((1, 2)),
            "contact_switch_error": ((loaded != hit) & switched).sum((1, 2)),
            "contact_switch_count": switched.sum((1, 2)),
            "wall_force_error": residual[:, 1, :4].norm(dim=-1).mean(-1),
            "normal_force_error": (normal_error.abs() * hit).sum((1, 2)),
            "tangent_force_error": (tangent_error.norm(dim=-1) * hit).sum((1, 2)),
            "contact_count": hit.sum((1, 2)),
            "button_displacement_mae_mm": (button_diff[..., 0].abs() * valid_button).sum(-1) * 1000,
            "button_peak_mae_mm": (peak_diff.abs() * valid_button).sum(-1) * 1000,
            "button_velocity_mae_m_s": (button_diff[..., 1].abs() * valid_button).sum(-1),
            "button_count": valid_button.sum(-1),
            "button_tp": ((geometric_trigger > 0.5) & trigger_true).float(),
            "button_fp": ((geometric_trigger > 0.5) & ~trigger_true).float(),
            "button_fn": ((geometric_trigger <= 0.5) & trigger_true).float(),
        }
