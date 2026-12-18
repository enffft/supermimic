"""Reference-independent M1 physics in local coordinates at 50 Hz."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from supermimic.kinematics.rotations import (
    projected_gravity,
    quat_apply,
    quat_apply_inverse,
    quat_integrate,
)
from supermimic.sugarv2.ball_task import JAW_TRAVEL
from supermimic.sugarv2.ball_teacher import BALL, BALL_VEL, CONTACT, QD, TCP, WHEELS, Q
from supermimic.sugarv2.command_latent import motor_coordinates
from supermimic.sugarv2.dynamic_reference import POSITION_JOINTS, TOOL
from supermimic.sugarv2.interaction_reference import DT
from supermimic.sugarv2.learned_dynamics import ARMS, LEGS
from supermimic.world_model.dynamics import MLP

VELOCITY_GROUPS = {
    "base_linear": slice(0, 3),
    "base_angular": slice(3, 6),
    "leg": slice(6, 18),
    "wheel": slice(18, 22),
    "arm": slice(22, 28),
    "jaw": slice(28, 29),
    "ball": slice(29, 32),
}
# Extra contact order, alongside two finger contacts already in packed state.
SUPPORT, BASKET_SUPPORT, COLLISION = slice(0, 4), 4, 5
EVENT_GROUPS = {
    "fingers": slice(0, 2),
    "wheels": slice(2, 6),
    "basket_support": slice(6, 7),
    "basket_collision": slice(7, 8),
}
STATE_DIM = 66
VELOCITY_DIM = 32
EVENT_DIM = 8


class Prediction(NamedTuple):
    state: torch.Tensor
    contacts: torch.Tensor
    logits: torch.Tensor


class PhysicalNormalization(nn.Module):
    """Parallel Welford, with physical priors until real samples are available."""

    def __init__(self, center, nominal):
        super().__init__()
        self.register_buffer("mean", center.clone())
        self.register_buffer("variance", nominal.square())
        self.register_buffer("floor", nominal * 0.25)
        self.register_buffer("count", center.new_zeros((), dtype=torch.float64))

    @property
    def scale(self):
        return self.variance.sqrt().maximum(self.floor)

    @torch.no_grad()
    def update(self, samples):
        if not len(samples):
            return
        variance, mean = torch.var_mean(samples, dim=0, unbiased=False)
        total = self.count + len(samples)
        fraction = (len(samples) / total).to(samples.dtype)
        delta = mean - self.mean
        updated_variance = (
            (1 - fraction) * self.variance
            + fraction * variance
            + fraction * (1 - fraction) * delta.square()
        )
        updated_mean = self.mean + fraction * delta
        if not (updated_mean.isfinite().all() & updated_variance.isfinite().all()):
            raise FloatingPointError("Non-finite world model normalization statistics")
        self.variance.copy_(updated_variance)
        self.mean.copy_(updated_mean)
        self.count.copy_(total)

    def forward(self, values):
        return ((values - self.mean) / self.scale).clamp(-10.0, 10.0)


def velocities(state, orientation):
    """Express world velocities in the specified frame, preserving servo order."""
    qd = state[..., QD]
    return torch.cat(
        (
            quat_apply_inverse(orientation, state[..., 7:10]),
            quat_apply_inverse(orientation, state[..., 10:13]),
            qd[..., list(LEGS)],
            qd[..., list(WHEELS)],
            qd[..., list(ARMS)],
            qd[..., -2:].mean(-1, keepdim=True),
            quat_apply_inverse(orientation, state[..., BALL_VEL]),
        ),
        dim=-1,
    )


class TrackingWorldModel(nn.Module):
    def __init__(self, spec, floor, kinematics, hidden=(512, 512, 512), *, joint_limits=False):
        super().__init__()
        self.floor = floor
        self.kinematics = kinematics
        self.joint_limits = joint_limits
        center, scale = motor_coordinates(spec)
        self.register_buffer("motor_center", center)
        self.register_buffer("motor_scale", scale)
        self.register_buffer("positions", torch.tensor(POSITION_JOINTS, device=center.device))
        if joint_limits:
            self.register_buffer("position_lower", spec.motor_low[self.positions], persistent=False)
            self.register_buffer("position_upper", spec.motor_high[self.positions], persistent=False)
        order = [*LEGS, *WHEELS, *ARMS]
        self.register_buffer("servo_order", torch.tensor(order, device=center.device).argsort())
        velocity_scale = center.new_tensor(
            [0.6, 0.6, 0.45] + [2.0] * 3 + [5.0] * 12 + [9.0] * 4 + [4.0] * 6 + [0.30] + [1.0] * 3
        )
        self.register_buffer("velocity_units", velocity_scale)
        initial_center = torch.cat(
            (
                center.new_tensor([0.35, 0.0, 0.0, -1.0]),
                center.new_zeros(6),
                center[self.positions],
                center[-1:],
                center.new_zeros(23 + 3 + 3 + EVENT_DIM),
            )
        )
        initial_scale = torch.cat(
            (
                center.new_tensor([0.15, 1.0, 1.0, 1.0]),
                velocity_scale[:6],
                center.new_ones(18),
                scale[-1:],
                velocity_scale[6:29],
                center.new_tensor([0.5, 0.5, 0.35]),
                velocity_scale[29:],
                center.new_ones(EVENT_DIM),
            )
        )
        self.state_norm = PhysicalNormalization(initial_center, initial_scale)
        self.delta_norm = PhysicalNormalization(
            center.new_zeros(VELOCITY_DIM), velocity_scale * 0.25
        )
        self.network = MLP(STATE_DIM + 46 + 1, hidden, VELOCITY_DIM + EVENT_DIM, last_gain=0.1)

    def local_state(self, state, contacts):
        root = state[..., 3:7]
        velocity = velocities(state, root)
        q = state[..., Q]
        return torch.cat(
            (
                state[..., 2:3] - self.floor,
                projected_gravity(root),
                velocity[..., :6],
                q.index_select(-1, self.positions),
                q[..., -2:].mean(-1, keepdim=True),
                velocity[..., 6:29],
                quat_apply_inverse(root, state[..., BALL] - state[..., :3]),
                velocity[..., 29:],
                state[..., CONTACT],
                contacts,
            ),
            dim=-1,
        )

    @torch.no_grad()
    def update_stats(self, state, contacts, following):
        self.state_norm.update(self.local_state(state, contacts))
        root = state[:, 3:7]
        self.delta_norm.update(velocities(following, root) - velocities(state, root))

    def predict(self, state, motor, previous, contacts, connected):
        root = state[:, 3:7]
        # Motor23 is already in calibrated servo coordinates. Replay stores SI
        # motor targets and normalizes at its boundary with this same mapping.
        x = torch.cat(
            (
                self.state_norm(self.local_state(state, contacts)),
                motor,
                previous,
                connected[:, None].to(state.dtype),
            ),
            dim=-1,
        )
        delta, logits = self.network(x).split((VELOCITY_DIM, EVENT_DIM), dim=-1)
        speed = velocities(state, root) + self.delta_norm.mean + delta * self.delta_norm.scale
        linear = quat_apply(root, speed[:, :3])
        angular = quat_apply(root, speed[:, 3:6])
        qd = torch.cat(
            (speed[:, 6:28].index_select(-1, self.servo_order), speed[:, 28:29].expand(-1, 2)), -1
        )
        position = state[:, :3] + 0.5 * DT * (state[:, 7:10] + linear)
        orientation = quat_integrate(
            root, 0.5 * DT * quat_apply_inverse(root, state[:, 10:13] + angular)
        )
        integrated = state[:, Q] + 0.5 * DT * (state[:, QD] + qd)
        position_joints = integrated[:, self.positions]
        jaw = integrated[:, -2:].mean(-1, keepdim=True)
        if self.joint_limits:
            # These servo endpoints agree with the URDF and compiled
            # hinge stops, including the asymmetric Piper joints.
            at_lower = position_joints <= self.position_lower
            at_upper = position_joints >= self.position_upper
            revolute_speed = qd[:, self.positions]
            revolute_speed = torch.where(at_lower, revolute_speed.clamp_min(0.0), revolute_speed)
            revolute_speed = torch.where(at_upper, revolute_speed.clamp_max(0.0), revolute_speed)
            qd = qd.index_copy(-1, self.positions, revolute_speed)
            jaw_speed = qd[:, -1:]
            jaw_speed = torch.where(jaw <= 0.0, jaw_speed.clamp_min(0.0), jaw_speed)
            jaw_speed = torch.where(jaw >= JAW_TRAVEL, jaw_speed.clamp_max(0.0), jaw_speed)
            qd = torch.cat((qd[:, :-2], jaw_speed.expand(-1, 2)), dim=-1)
            position_joints = position_joints.clamp(self.position_lower, self.position_upper)
        joints = torch.zeros_like(integrated).index_copy(-1, self.positions, position_joints)
        jaw = jaw.clamp(0.0, JAW_TRAVEL)
        joints = torch.cat((joints[:, :-2], jaw.expand(-1, 2)), dim=-1)
        ball_velocity = quat_apply(root, speed[:, 29:])
        ball = state[:, BALL] + 0.5 * DT * (state[:, BALL_VEL] + ball_velocity)
        return position, orientation, linear, angular, joints, qd, ball, ball_velocity, logits

    def forward(self, state, motor, previous, contacts, connected):
        position, orientation, linear, angular, joints, qd, ball, ball_velocity, logits = (
            self.predict(state, motor, previous, contacts, connected)
        )
        tcp, tool, tcp_velocity = self.kinematics(
            position, orientation, linear, angular, joints, qd
        )
        # CONNECT keeps the existing tool-frame anchor. Only the actual
        # constraint input (after the existing release protocol) enables it.
        relative = state[:, BALL] - state[:, TCP]
        rotated = quat_apply(tool, quat_apply_inverse(state[:, TOOL], relative))
        ball = torch.where(connected[:, None], tcp + rotated, ball)
        ball_velocity = torch.where(
            connected[:, None], tcp_velocity + (rotated - relative) / DT, ball_velocity
        )
        probability = logits.sigmoid()
        packed = torch.cat(
            (
                position,
                orientation,
                linear,
                angular,
                joints,
                qd,
                tcp,
                ball,
                ball_velocity,
                probability[:, :2],
                tool,
                tcp_velocity,
            ),
            -1,
        )
        return Prediction(packed, probability[:, 2:], logits)


def world_model_step(
    model, state, contacts, observed, motor, previous, connected, mask, labels, label_mask
):
    evaluated = mask | label_mask
    neutral = state.new_zeros(state.shape[-1])
    neutral[3] = neutral[TOOL.start] = 1.0
    state = torch.where(evaluated, state, neutral)
    contacts = torch.where(evaluated, contacts, 0.0)
    target = torch.where(mask, observed, state.detach())
    motor = torch.where(evaluated, motor, 0.0)
    last = torch.where(evaluated, previous, 0.0)
    prediction = model(state, motor, last, contacts, connected & evaluated[:, 0])
    speed = velocities(prediction.state, state[:, 3:7]) - velocities(target, state[:, 3:7])
    normalized = speed / model.delta_norm.scale
    position = prediction.state[:, :3] - target[:, :3]
    tilt = projected_gravity(prediction.state[:, 3:7]) - projected_gravity(target[:, 3:7])
    pose = prediction.state[:, 3:7]
    # Dot-product orientation loss is invariant to quaternion sign.
    rotation = (1.0 - (pose * target[:, 3:7]).sum(-1).square()).clamp_min(0.0)
    joint = prediction.state[:, Q] - target[:, Q]
    ball = prediction.state[:, BALL] - target[:, BALL]
    geometry = torch.stack(
        (
            (position / 0.05).square().mean(-1) + rotation / 0.05**2,
            (joint[:, list(LEGS)] / 0.1).square().mean(-1),
            (joint[:, list(ARMS)] / 0.1).square().mean(-1),
            (joint[:, -2:] / 0.005).square().mean(-1),
            (ball / 0.05).square().mean(-1),
        ),
        -1,
    )
    errors = torch.stack(
        [normalized[:, sl].square().mean(-1) for sl in VELOCITY_GROUPS.values()], -1
    )
    loss = torch.where(mask, torch.cat((errors, geometry), -1), 0.0).sum(0)
    si = torch.stack(
        [speed[:, sl].square().mean(-1) for sl in VELOCITY_GROUPS.values()]
        + [
            position.square().mean(-1),
            tilt.square().mean(-1),
            joint[:, list(LEGS)].square().mean(-1),
            joint[:, list(ARMS)].square().mean(-1),
            joint[:, -2:].square().mean(-1),
            ball.square().mean(-1),
        ],
        -1,
    )
    squared = torch.where(mask, si, 0.0).sum(0)
    bce = F.binary_cross_entropy_with_logits(
        prediction.logits, torch.where(label_mask, labels, 0.0), reduction="none"
    )
    groups = torch.stack([bce[:, sl].mean(-1) for sl in EVENT_GROUPS.values()], -1)
    events = torch.where(label_mask, groups, 0.0).sum(0)
    state = torch.where(mask, prediction.state, neutral.detach())
    contacts = torch.where(mask, prediction.contacts, 0.0)
    return state, contacts, (loss, squared, events)


def world_model_loss(model, batch, step=world_model_step):
    """Return sum over valid steps per group, plus unscaled SI squared error."""
    initial = batch["state"][:, 0]
    present = (batch["valid"] | batch["event_valid"]).any(1, keepdim=True)
    neutral = initial.new_zeros(initial.shape[-1])
    neutral[3] = neutral[TOOL.start] = 1.0
    state = torch.where(present, initial, neutral)
    contacts = torch.where(present, batch["contacts"][:, 0], 0.0)
    totals = []
    for t in range(batch["motor"].shape[1]):
        labels = torch.cat((batch["next"][:, t, CONTACT], batch["next_contacts"][:, t]), -1)
        state, contacts, terms = step(
            model,
            state,
            contacts,
            batch["next"][:, t],
            batch["motor"][:, t],
            batch["previous"][:, t],
            batch["connected"][:, t],
            batch["valid"][:, t, None],
            labels,
            batch["event_valid"][:, t, None],
        )
        totals.append(terms)
    return tuple(torch.stack(values).sum(0) for values in zip(*totals, strict=True))
