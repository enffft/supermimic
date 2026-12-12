"""Versioned Go2W ordering and configurable mixed motor control."""

from dataclasses import dataclass
from pathlib import Path

import torch

from unisupermimic.rl.contracts.layout import DirectPolicySpec, StateLayout

LEGS = ("FL", "FR", "RL", "RR")
LEG_JOINTS = tuple(f"robot/{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf"))
WHEEL_JOINTS = tuple(f"robot/{leg}_wheel_joint" for leg in LEGS)
# Logical order differs from MJCF traversal order; every sim index is resolved by name.
JOINTS = LEG_JOINTS + WHEEL_JOINTS
DEFAULT_Q = (0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5)
EFFORT = (23.7, 23.7, 45.43) * 4 + (15.0,) * 4
LAYOUT = StateLayout(12, 16, 16, version="go2w_compact_state_v1")
POLICY_SPEC = DirectPolicySpec((12, 12, 4, 3, 3, 16), (1.0, 0.2, 0.05, 0.5, 1.0, 1.0), action_dim=16)
TGI_CHECKPOINT_SCHEMA = "go2w_tgi_blind_v1_named_actuators"
TGI_V2_CHECKPOINT_SCHEMA = "go2w_tgi_blind_v2_per_joint_actions"
TGI_PROFILES = {
    TGI_CHECKPOINT_SCHEMA: "go2w_tgi_blind_v1",
    TGI_V2_CHECKPOINT_SCHEMA: "go2w_tgi_blind_v2",
}
MODEL = Path(__file__).resolve().parents[3] / "assets/robots/go2w/flat.xml"


@dataclass
class MixedControlCfg:
    dt: float = 0.02
    leg_position_scale: float = 0.25
    full_leg_target_range: bool = False
    leg_limit_fraction: float = 0.90
    leg_kp: float = 40.0
    leg_kd: float = 1.0
    wheel_kp: float = 0.0
    wheel_kd: float = 0.5
    wheel_velocity_scale: float = 15.0
    leg_effort_limits: tuple[float, ...] = (23.7, 23.7, 45.43) * 4
    wheel_effort_limits: tuple[float, ...] = (15.0,) * 4
    leg_action_mode: str = "legacy"
    leg_action_scales: tuple[float, float, float] = (0.25, 0.60, 0.80)

    @property
    def uses_full_range(self):
        return self.leg_action_mode == "full_range" or (
            self.leg_action_mode == "legacy" and self.full_leg_target_range
        )

    def validate(self):
        import math

        values = (self.dt, self.leg_position_scale, self.leg_kp, self.leg_kd,
                  self.wheel_kd, self.wheel_velocity_scale)
        if any(not math.isfinite(x) or x <= 0 for x in values) or self.wheel_kp != 0:
            raise ValueError("Mixed control requires positive finite gains/scales and wheel_kp=0")
        if not isinstance(self.full_leg_target_range, bool) or not 0 < self.leg_limit_fraction <= 1:
            raise ValueError("Expected boolean target mapping and joint limit fraction in (0,1]")
        if self.leg_action_mode not in ("legacy", "full_range", "per_joint_offset"):
            raise ValueError("Unknown Go2W leg action mode")
        if self.leg_action_mode == "per_joint_offset" and self.full_leg_target_range:
            raise ValueError("Disable the legacy full-range switch for per-joint offsets")
        if len(self.leg_action_scales) != 3 or any(
            not math.isfinite(x) or x <= 0 for x in self.leg_action_scales
        ):
            raise ValueError("Expected positive finite hip/thigh/calf scales")
        limits = tuple(self.leg_effort_limits) + tuple(self.wheel_effort_limits)
        if len(self.leg_effort_limits) != 12 or len(self.wheel_effort_limits) != 4:
            raise ValueError("Expected twelve leg and four wheel effort limits")
        if any(not math.isfinite(x) or not 0 < x <= maximum for x, maximum in zip(limits, EFFORT)):
            raise ValueError("Controller effort limits exceed official motor ctrlrange")


def soft_limits(device="cpu", fraction=0.90):
    if not 0 < fraction <= 1:
        raise ValueError("Joint limit fraction must be in (0,1]")
    bounds = torch.tensor([
        (-1.0472, 1.0472), (-1.5708, 3.4907), (-2.7227, -0.83776),
        (-1.0472, 1.0472), (-1.5708, 3.4907), (-2.7227, -0.83776),
        (-1.0472, 1.0472), (-0.5236, 4.5379), (-2.7227, -0.83776),
        (-1.0472, 1.0472), (-0.5236, 4.5379), (-2.7227, -0.83776),
    ], device=device)
    mid, radius = bounds.mean(-1), (bounds[:, 1] - bounds[:, 0]) * (fraction * 0.5)
    return torch.stack((mid - radius, mid + radius), -1)


def leg_action_span(signed, control, default_q, limits):
    if control.uses_full_range:
        return torch.where(signed >= 0, limits[:, 1] - default_q, default_q - limits[:, 0])
    if control.leg_action_mode == "per_joint_offset":
        return default_q.new_tensor(tuple(control.leg_action_scales) * 4)
    return control.leg_position_scale


def leg_position_target(action, control, default_q, limits, *, clamp_target=True):
    """Map normalized leg actions about the nominal pose using the checkpoint protocol."""
    a = action[..., :12].clamp(-1, 1)
    target = default_q + a * leg_action_span(a, control, default_q, limits)
    return target.clamp(limits[:, 0], limits[:, 1]) if clamp_target else target


def wheel_velocity_target(action, control):
    return control.wheel_velocity_scale * action[..., 12:].clamp(-1, 1)


def mixed_torque(q_leg, qd, action, control, default_q, limits):
    """Same differentiable law for substep effort control and imagined torque."""
    a = action.clamp(-1, 1)
    target = leg_position_target(a, control, default_q, limits)
    leg = control.leg_kp * (target - q_leg) - control.leg_kd * qd[..., :12]
    wheel = control.wheel_kd * (wheel_velocity_target(a, control) - qd[..., 12:])
    effort = a.new_tensor(tuple(control.leg_effort_limits) + tuple(control.wheel_effort_limits))
    return torch.cat((leg, wheel), -1).clamp(-effort, effort)
