"""Categorical velocity commands and independent per-world terrain progress."""

import math

import torch

COMMAND_TYPES = ("forward", "backward", "lateral", "turning", "mixed", "standing")
FORWARD, BACKWARD, LATERAL, TURNING, MIXED, STANDING = range(len(COMMAND_TYPES))


class VelocitySampler:
    """Sample pure signed axes and coupled body-frame commands from reset RNG."""

    def __init__(self, cfg, device):
        probabilities = cfg["command_probabilities"]
        weights = [probabilities[name] for name in COMMAND_TYPES]
        if (
            set(probabilities) != set(COMMAND_TYPES)
            or min(weights) < 0
            or not math.isclose(sum(weights), 1)
        ):
            raise ValueError("Velocity command probabilities must cover six classes and sum to 1")
        bounds = [cfg[f"{name}_range"] for name in ("vx", "vy", "wz")]
        if any(not lo < 0 < hi for lo, hi in bounds) or any(-lo != hi for lo, hi in bounds[1:]):
            raise ValueError("Velocity ranges must straddle zero, with symmetric side/yaw ranges")
        linear = cfg["low_linear_speed_range"]
        angular = cfg["low_angular_speed_range"]
        if not (
            0 < linear[0] < linear[1] < min(-bounds[0][0], bounds[0][1], bounds[1][1])
            and 0 < angular[0] < angular[1] < bounds[2][1]
            and 0 <= cfg["low_speed_fraction"] <= 1
        ):
            raise ValueError("Low-speed ranges must fit inside the configured command ranges")
        self.device = torch.device(device)
        self.cumulative = torch.tensor(weights, device=device, dtype=torch.float32).cumsum(0)[:-1]
        self.bounds = torch.tensor(bounds, device=device, dtype=torch.float32)
        self.low_fraction = cfg["low_speed_fraction"]
        self.linear = linear
        self.angular = angular

    def sample(self, count, generator):
        unit = torch.rand(count, 8, device=self.device, generator=generator)
        mode = torch.searchsorted(self.cumulative, unit[:, 0].contiguous(), right=True)
        low = (unit[:, 1] < self.low_fraction) & (mode != STANDING)
        lateral_sign = 2 * (unit[:, 2] >= 0.5).float() - 1
        yaw_sign = 2 * (unit[:, 3] >= 0.5).float() - 1
        lin_lo, lin_hi = self.linear
        yaw_lo, yaw_hi = self.angular
        linear_speed = lin_lo + (lin_hi - lin_lo) * unit[:, 4]
        yaw_speed = yaw_lo + (yaw_hi - yaw_lo) * unit[:, 6]
        forward = torch.where(low, linear_speed, lin_hi + (self.bounds[0, 1] - lin_hi) * unit[:, 4])
        backward = -torch.where(
            low, linear_speed, lin_hi + (-self.bounds[0, 0] - lin_hi) * unit[:, 4]
        )
        lateral = lateral_sign * torch.where(
            low, linear_speed, lin_hi + (self.bounds[1, 1] - lin_hi) * unit[:, 5]
        )
        turning = yaw_sign * torch.where(
            low, yaw_speed, yaw_hi + (self.bounds[2, 1] - yaw_hi) * unit[:, 6]
        )
        pure = torch.stack(
            (
                forward * (mode == FORWARD) + backward * (mode == BACKWARD),
                lateral * (mode == LATERAL),
                turning * (mode == TURNING),
            ),
            dim=1,
        )
        heading = 2 * math.pi * unit[:, 7]
        mixed_low = torch.stack(
            (linear_speed * heading.cos(), linear_speed * heading.sin(), yaw_sign * yaw_speed),
            dim=1,
        )
        mixed_full = torch.lerp(self.bounds[:, 0], self.bounds[:, 1], unit[:, 4:7])
        mixed = torch.where(low[:, None], mixed_low, mixed_full)
        return torch.where((mode == MIXED)[:, None], mixed, pure), mode, low


def advance_terrain(level, count, success, *, max_level, required):
    """Settle one terminal outcome per selected row. Failures retain progress."""
    count = count + (success & (level < max_level))
    promotion = count >= required
    return (
        (level + promotion.long()).clamp_max(max_level),
        count.masked_fill(promotion, 0),
        promotion,
    )
