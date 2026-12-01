"""Reference-free Planner and Tracker for the M1 whole-body action interface."""

import torch
from torch import nn
from torch.nn import functional as F

from supermimic.sugarv2.ball_task import JAW_TRAVEL
from supermimic.world_model.dynamics import MLP

ACTIONS = 23
COMMAND_SIZE = 16
TRACKER_SIZE = 95
PLANNER_SIZE = 116
COMMAND_GROUPS = (slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 15), slice(15, 16))


def orthogonalize(rotation):
    first, second = rotation.reshape(*rotation.shape[:-1], 3, 2).unbind(-1)
    axis_x = first.new_tensor((1.0, 0.0, 0.0))
    first = F.normalize(torch.where(first.norm(dim=-1, keepdim=True) > 1e-5, first, axis_x), dim=-1)
    second = second - (first * second).sum(-1, keepdim=True) * first
    spare = (first.abs().argmin(dim=-1, keepdim=True) == torch.arange(3, device=first.device)).to(
        first.dtype
    )
    spare = spare - (spare * first).sum(-1, keepdim=True) * first
    second = F.normalize(
        torch.where(second.norm(dim=-1, keepdim=True) > 1e-5, second, spare), dim=-1
    )
    return torch.stack((first, second), dim=-1).flatten(-2)


class CommandSpace(nn.Module):
    def __init__(self, lower, upper):
        super().__init__()
        self.register_buffer("center", (lower + upper) / 2.0)
        self.register_buffer("scale", (upper - lower) / 2.0)

    @classmethod
    def from_training(cls, refs):
        commands = torch.cat([torch.as_tensor(ref.command, dtype=torch.float32) for ref in refs])
        physical_lower = torch.tensor([-0.9, -0.35, -1.2, 0.23, -0.60, -0.60, -0.85, -0.75, -0.72])
        physical_upper = torch.tensor([0.9, 0.35, 1.2, 0.57, 0.60, 0.60, 0.95, 0.75, 0.75])
        minimum_span = torch.tensor([0.18, 0.07, 0.20, 0.04, 0.12, 0.12, 0.12, 0.10, 0.10])
        lower = commands[:, :9].amin(dim=0)
        upper = commands[:, :9].amax(dim=0)
        lower[:3] = lower[:3].clamp_max(0.0)
        upper[:3] = upper[:3].clamp_min(0.0)
        center = (lower + upper) / 2.0
        scale = torch.maximum(0.6 * (upper - lower), minimum_span / 2.0)
        lower = (center - scale).maximum(physical_lower)
        upper = (center + scale).minimum(physical_upper)
        if (upper <= lower).any():
            raise ValueError("Training commands fall outside the configured M1 ranges")
        return cls(
            torch.cat((lower, torch.full((6,), -1.0), torch.zeros(1))),
            torch.cat((upper, torch.ones(6), torch.tensor([JAW_TRAVEL]))),
        )

    def normalize(self, physical):
        return (physical - self.center) / self.scale

    def physical(self, normalized):
        return self.center + normalized * self.scale

    def project(self, normalized):
        return torch.cat(
            (
                normalized[..., :9].clamp(-1.0, 1.0),
                orthogonalize(normalized[..., 9:15]),
                normalized[..., 15:].clamp(-1.0, 1.0),
            ),
            dim=-1,
        )


def command_errors(prediction, target):
    return torch.stack(
        [
            (prediction[..., group] - target[..., group]).square().mean(-1)
            for group in COMMAND_GROUPS
        ],
        dim=-1,
    )


class Planner(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        if latent_dim not in (0, 8):
            raise ValueError("latent_dim must be 0 or 8")
        self.encoder = MLP(PLANNER_SIZE, (256, 128), 64)
        self.command_head = nn.Linear(64, COMMAND_SIZE)
        nn.init.orthogonal_(self.command_head.weight, gain=0.03)
        with torch.no_grad():
            self.command_head.bias.zero_()
            self.command_head.bias[[9, 12]] = 0.8
        self.latent_head = nn.Linear(64, latent_dim) if latent_dim else None

    def forward(self, observations):
        features = F.silu(self.encoder(observations))
        latent = (
            self.latent_head(features).tanh() if self.latent_head is not None else features[..., :0]
        )
        return self.command_head(features), latent


class Tracker(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.network = MLP(
            TRACKER_SIZE + COMMAND_SIZE + latent_dim, (256, 192, 128), ACTIONS, last_gain=0.03
        )

    def forward(self, observations, command, latent):
        return self.network(torch.cat((observations, command, latent), dim=-1))


class HierarchicalActor(nn.Module):
    def __init__(self, commands, latent_dim=8):
        super().__init__()
        self.commands = commands
        self.planner = Planner(latent_dim)
        self.tracker = Tracker(latent_dim)

    def forward(self, planner_obs, tracker_obs, command_drift=None, *, zero_latent=False):
        raw, latent = self.planner(planner_obs)
        clean = torch.cat(
            (raw[..., :9].tanh(), orthogonalize(raw[..., 9:15]), raw[..., 15:].tanh()), dim=-1
        )
        used = clean
        if command_drift is not None:
            # Only the first nine physical channels are perturbed.
            motion = (clean[..., :9] + command_drift / self.commands.scale[:9]).clamp(-1.0, 1.0)
            used = torch.cat((motion, clean[..., 9:]), dim=-1)
        mean = self.tracker(tracker_obs, used, torch.zeros_like(latent) if zero_latent else latent)
        return mean, clean, used, latent
