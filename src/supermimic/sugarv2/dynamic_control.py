"""M1 heading velocity and jaw execution coordinates shared by collection and imagination."""

from dataclasses import dataclass

import torch

from supermimic.kinematics.rotations import heading_yaw, projected_gravity, wrap_to_pi
from supermimic.sugarv2.ball_task import JAW_TRAVEL


FIXED_PRIOR_RESIDUAL = "fixed_prior_residual"
TABLE_CONTROL_MODES = ("dual_head_total_ff_v1", FIXED_PRIOR_RESIDUAL)


@dataclass(frozen=True)
class ActionConfig:
    jaw_mode: str = "direct"
    jaw_residual_scale_m: float = .015
    mode: str = "direct"
    leg_residual_scale_rad: float = .35
    wheel_residual_scale_rad_s: float = 3.
    arm_residual_scale_rad: float = .35


@dataclass(frozen=True)
class TaskConfig:
    velocity_command: str = "nominal"
    grasp_wait_seconds: float = 0.
    basket_heading_gate: bool = False
    basket_heading_tolerance_deg: float = 20.
    basket_heading_wait_seconds: float = 5.


def basket_heading_error(root, basket):
    direction = basket[..., :2] - root[..., :2]
    return wrap_to_pi(heading_yaw(root[..., 3:7]) - torch.atan2(direction[..., 1], direction[..., 0]))


def heading_velocity(root):
    """Heading-frame vx, vy and Euler yaw rate from the world root twist (wxyz)."""
    w, x, y, z = root[..., 3:7].unbind(-1)
    fx, fy, fz = 1. - 2. * (y.square() + z.square()), 2. * (x * y + w * z), 2. * (x * z - w * y)
    planar_sq = (fx.square() + fy.square()).clamp_min(1e-8)
    vx, vy = root[..., 7:9].unbind(-1)
    wx, wy, wz = root[..., 10:13].unbind(-1)
    rate = wz - fz * (fx * wx + fy * wy) / planar_sq
    scale = planar_sq.rsqrt()
    return torch.stack(((fx * vx + fy * vy) * scale, (fx * vy - fy * vx) * scale, rate), dim=-1)


def root_pose_errors(actual, reference):
    """Component-wise squared XY, height, gravity chord and wrapped yaw errors."""
    pos = (actual[..., :3] - reference[..., :3]).square()
    q, target = actual[..., 3:7], reference[..., 3:7]
    tilt = (projected_gravity(q) - projected_gravity(target)).square().sum(-1)
    yaw = wrap_to_pi(heading_yaw(q) - heading_yaw(target)).square()
    return pos[..., :2].sum(-1), pos[..., 2], tilt, yaw


def roll_pitch(q):
    x, y, z = projected_gravity(q).unbind(-1)
    return torch.stack((torch.atan2(-y, -z), torch.atan2(x, torch.sqrt(y.square() + z.square()))), dim=-1)


def jaw_slide(executed):
    return (executed + 1.) * (.5 * JAW_TRAVEL)


def execute_action(logits, reference_jaw, config, diagnostics=None):
    """Map pre-tanh logits to the historical normalized actuator coordinates."""
    bounded = logits.tanh()
    if config.jaw_mode == "reference_residual":
        residual = bounded[..., -1] * config.jaw_residual_scale_m
        command = (reference_jaw + residual).clamp(0., JAW_TRAVEL)
        executed = torch.cat((bounded[..., :-1], (command * (2. / JAW_TRAVEL) - 1.)[..., None]), dim=-1)
    else:
        command = jaw_slide(bounded[..., -1])
        residual = torch.zeros_like(command)
        executed = bounded
    if diagnostics is not None:
        diagnostics.append(torch.stack((reference_jaw, residual, command), dim=-1))
    return executed
