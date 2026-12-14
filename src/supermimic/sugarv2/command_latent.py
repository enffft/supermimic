"""M1 reference encoder and deployable Command–Latent motion decoder."""

import torch
from torch import nn

from supermimic.kinematics.rotations import (
    projected_gravity,
    quat_apply_inverse,
    quat_conjugate,
    quat_mul,
    rot6d_from_quat,
)
from supermimic.sugarv2.ball_task import JAW_TRAVEL
from supermimic.sugarv2.ball_teacher import BALL, BALL_VEL, GOAL_SIZE, TCP, WHEELS
from supermimic.sugarv2.dynamic_execution import TORQUE_INDICES, compose_motion
from supermimic.sugarv2.dynamic_reference import COMMAND, JOINTS, REF_TCP, TCP_VEL, TOOL
from supermimic.sugarv2.learned_dynamics import ARMS, LEGS, PROPRIO_DIM, physical_proprioception
from supermimic.world_model.dynamics import MLP

OBSERVATION_DIM = 100
COMMAND_DIM = 17
LATENT_DIM = 64
ACTION_GROUPS = {"leg": LEGS, "wheel": WHEELS, "arm": ARMS, "jaw": (22,)}
CONTRACT = "m1_command_latent_full_motion"


def physical_observation(state, last, basket, half, rim, floor, radius, *, proprio=None):
    """Deployment observation in SI units with the last normalized Motor23."""
    root, quat = state[:, :3], state[:, 3:7]
    if proprio is None:
        proprio = physical_proprioception(state)

    def local(vector):
        return quat_apply_inverse(quat, vector)

    opening = basket.clone()
    opening[2] = rim
    geometry = torch.cat((half, state.new_tensor([radius]), (opening - basket)[2:]))
    return torch.cat(
        (
            proprio,
            last,
            root[:, 2:3] - floor,
            local(state[:, TCP] - root),
            rot6d_from_quat(quat_mul(quat_conjugate(quat), state[:, TOOL])),
            local(state[:, TCP_VEL] - state[:, 7:10]),
            local(state[:, BALL] - root),
            local(state[:, BALL_VEL] - state[:, 7:10]),
            local(opening - root),
            geometry.expand(len(state), -1),
        ),
        dim=-1,
    )


def explicit_command(reference, floor):
    root, quat = reference[:, :3], reference[:, 3:7]
    target = reference[:, REF_TCP]
    return torch.cat(
        (
            reference[:, COMMAND],
            root[:, 2:3] - floor,
            projected_gravity(quat),
            quat_apply_inverse(quat, target[:, :3] - root),
            rot6d_from_quat(quat_mul(quat_conjugate(quat), target[:, 3:7])),
            reference[:, JOINTS][:, -2:].mean(dim=-1, keepdim=True),
        ),
        dim=-1,
    )


def conditions(bank, state, last, clip, frame, gate, *, proprio=None):
    future = bank.get_future(clip, frame, gate)
    observation = physical_observation(
        state,
        last,
        bank.basket,
        bank.half,
        bank.rim,
        bank.signature[1],
        bank.radius,
        proprio=proprio,
    )
    return (
        observation,
        explicit_command(future[:, 0], bank.signature[1]),
        bank.reference_features(state, future),
    )


def motor_coordinates(spec):
    return (
        torch.cat((spec.motor_center, spec.kp.new_tensor([JAW_TRAVEL / 2]))),
        torch.cat((spec.motor_scale, spec.kp.new_tensor([JAW_TRAVEL / 2]))),
    )


def motion_bounds(spec):
    return (
        torch.cat((spec.motor_low, spec.kp.new_zeros(1))),
        torch.cat((spec.motor_high, spec.kp.new_tensor([JAW_TRAVEL]))),
    )


def inverse_motion(motor, torque, spec):
    """Nearest legal motion to a requested normalized equivalent motor command."""
    center, scale = motor_coordinates(spec)
    target = center + scale * motor
    raw = target.clone()
    raw[..., list(TORQUE_INDICES)] -= torque / spec.kp
    low, high = motion_bounds(spec)
    return raw.clamp(low, high), raw, target


def normalize_inputs(values, center, scale):
    return ((values - center) / scale).clamp(-15.0, 15.0)


class ActionDecoder(nn.Module):
    """Standalone physical observation, SI command and latent to complete motion target."""

    def __init__(self, spec, proprio_center, proprio_scale):
        super().__init__()
        if proprio_center.numel() != PROPRIO_DIM:
            raise ValueError("Expected the M1 proprioceptive contract")
        # The unnormalized tail is last Motor23, height, TCP, ball and basket.
        tail_center = spec.kp.new_zeros(OBSERVATION_DIM - PROPRIO_DIM)
        tail_center[23] = 0.35
        tail_scale = spec.kp.new_tensor(
            [1.0] * 23
            + [0.15]
            + [0.5] * 3
            + [1.0] * 6
            + [1.0] * 3
            + [1.0] * 3
            + [1.0] * 3
            + [1.0] * 3
            + [0.25] * 2
            + [0.05, 0.2]
        )
        cmd_center = spec.kp.new_zeros(COMMAND_DIM)
        cmd_center[3], cmd_center[-1] = 0.35, JAW_TRAVEL / 2
        cmd_scale = spec.kp.new_tensor(
            [0.6, 0.4, 1.2, 0.15, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, *([1.0] * 6), JAW_TRAVEL / 2]
        )
        action_center, motor_scale = motor_coordinates(spec)
        low, high = motion_bounds(spec)
        buffers = {
            "obs_center": torch.cat((proprio_center.to(spec.kp), tail_center)),
            "obs_scale": torch.cat((proprio_scale.to(spec.kp), tail_scale)),
            "command_center": cmd_center,
            "command_scale": cmd_scale,
            "action_center": action_center,
            "action_lower": low,
            "action_upper": high,
            "negative_scale": action_center - low,
            "positive_scale": high - action_center,
            "motor_scale": motor_scale,
        }
        for name, value in buffers.items():
            self.register_buffer(name, value)
        self.network = MLP(
            OBSERVATION_DIM + COMMAND_DIM + LATENT_DIM, (256, 192, 128), 23, last_gain=0.035
        )

    def logits(self, observation, command, latent):
        observation = normalize_inputs(observation, self.obs_center, self.obs_scale)
        command = normalize_inputs(command, self.command_center, self.command_scale)
        return self.network(torch.cat((observation, command, latent), dim=-1))

    def motion(self, logits):
        action = logits.tanh()
        scale = torch.where(logits >= 0, self.positive_scale, self.negative_scale)
        return (self.action_center + scale * action).clamp(self.action_lower, self.action_upper)

    def forward(self, observation, command, latent):
        return self.motion(self.logits(observation, command, latent))


class CommandLatentTeacher(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.encoder = MLP(GOAL_SIZE, (192, 128), LATENT_DIM)
        self.decoder = decoder

    def encode(self, command, reference_features):
        return command, self.encoder(reference_features).tanh()

    def forward(self, observation, command, reference_features):
        return self.decoder.logits(observation, *self.encode(command, reference_features))


class TeacherControl:
    """Glue used only on the reference-controlled simulation path."""

    def __init__(self, actor, dynamics, spec):
        self.actor, self.dynamics, self.spec = actor, dynamics, spec

    def condition(self, bank, state, last, clip, frame, gate):
        return conditions(bank, state, last, clip, frame, gate)

    @torch.no_grad()
    def feedforward(self, state):
        proprio = physical_proprioception(state).to(self.dynamics.kp.device)
        torque, _ = self.dynamics.limited(proprio[:, None])
        return torque.to(state.device)

    def execute(self, raw, state, *, torque=None):
        torque = self.feedforward(state) if torque is None else torque
        return compose_motion(self.actor.decoder.motion(raw), torque, self.spec)


def exploration_std(decoder, means):
    """Calibrate a frozen per-channel Gaussian using local tanh sensitivity."""
    physical = means.new_full((23,), 0.0085)
    physical[list(WHEELS)] = 0.165
    physical[list(ARMS)] = 0.009
    physical[-1] = 0.0007
    scale = torch.where(means >= 0, decoder.positive_scale, decoder.negative_scale)
    # Robust typical slope, with a floor for closed or fully open jaws and rare limits.
    slope = (scale * (1.0 - means.tanh().square())).median(dim=0).values
    floor = 0.05 * (decoder.positive_scale + decoder.negative_scale) / 2
    return (physical / slope.maximum(floor)).clamp(0.001, 0.25)
