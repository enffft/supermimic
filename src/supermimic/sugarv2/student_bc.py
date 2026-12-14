"""Reference-free M1 Student observations and dual-head behavior cloning model."""

import torch
from torch import nn

from supermimic.kinematics.rotations import (
    quat_apply_inverse,
    quat_conjugate,
    quat_mul,
    rot6d_from_quat,
)
from supermimic.sugarv2.ball_task import JAW_TRAVEL
from supermimic.sugarv2.ball_teacher import BALL, BALL_VEL, CONTACT, QD, TCP, WHEELS, Q
from supermimic.sugarv2.dynamic_execution import compose_motor23
from supermimic.sugarv2.dynamic_reference import ASSIST_ACTIVE, PLACE, RELEASED, TASK, TCP_VEL, TOOL

SCHEMA = "m1_recurrent_dual_head_bc"
PHASES = ("approach", "turn", "grasp", "lift", "carry", "deposit", "retreat")
OBS_DIM = 122
LAST_ACTION = slice(61, 84)


def physical_observation(
    state, last, gate, basket, half, rim, floor, radius, target_count, initial_ball_z
):
    """Use only current sensors, task geometry and physics-derived interaction events."""
    root, base = state[:, :3], state[:, 3:7]

    def local(vector):
        return quat_apply_inverse(base, vector)

    ball = state[:, BALL]
    ball_to_tcp = ball - state[:, TCP]
    contact = state[:, CONTACT]
    above_opening = ((ball[:, :2] - basket[:2]).abs() + radius <= half).all(-1)
    held = gate[:, ASSIST_ACTIVE].bool() | (gate[:, PLACE].bool() & contact.bool().all(-1))
    released = gate[:, RELEASED].bool()
    approach = torch.where(state[:, 12].abs() > 0.35, 1, 0)
    phase = torch.where(ball_to_tcp.norm(dim=-1) < 0.15, 2, approach)
    lifting = contact.bool().all(-1) & (ball[:, 2] - initial_ball_z > 0.008)
    phase = torch.where(lifting, 3, phase)
    phase = torch.where(held, 4, phase)
    phase = torch.where(held & above_opening & (ball[:, 2] > rim), 5, phase)
    phase = torch.where(released, 6, phase)
    opening_center = basket.expand_as(root).clone()
    opening_center[:, 2] = rim
    geometry = state.new_tensor([*half.tolist(), radius, rim - float(basket[2])]).expand(
        len(state), -1
    )
    obs = torch.cat(
        (
            (root[:, 2:3] - floor),
            rot6d_from_quat(base),
            local(state[:, 7:10]),
            local(state[:, 10:13]),
            state[:, Q],
            state[:, QD],
            last,
            local(state[:, TCP] - root),
            rot6d_from_quat(quat_mul(quat_conjugate(base), state[:, TOOL])),
            local(state[:, TCP_VEL]),
            local(ball - root),
            local(state[:, BALL_VEL]),
            local(opening_center - root),
            geometry,
            contact,
            torch.stack((held, released), dim=-1).float(),
            torch.nn.functional.one_hot(phase, num_classes=len(PHASES)).float(),
            torch.stack((gate[:, TASK], target_count), dim=-1).float() / 4.0,
        ),
        dim=-1,
    )
    return obs, phase


def label_coordinates(std, spec):
    """Separate SI scale floors for position, wheel speed, aperture and torque."""
    floor = spec.motor_scale.new_full((23,), 0.04)
    floor[list(WHEELS)] = 0.2
    floor[-1] = 0.002
    return torch.maximum(
        std,
        torch.cat(
            (
                floor,
                0.01 * spec.kp,
                floor
                / torch.cat(
                    (
                        spec.motor_scale,
                        spec.motor_scale.new_tensor([JAW_TRAVEL / 2]),
                    )
                ),
            )
        ),
    )


class RecurrentStudent(nn.Module):
    def __init__(self, center, scale, output_center, output_scale, spec):
        super().__init__()
        self.register_buffer("obs_center", center)
        self.register_buffer("obs_scale", scale)
        self.register_buffer("output_center", output_center)
        self.register_buffer("output_scale", output_scale)
        self.register_buffer("action_low", torch.cat((spec.motor_low, spec.kp.new_zeros(1))))
        self.register_buffer(
            "action_high", torch.cat((spec.motor_high, spec.kp.new_tensor([JAW_TRAVEL])))
        )
        self.register_buffer("torque_bound", spec.torque_bound)
        self.encoder = nn.Sequential(
            nn.Linear(OBS_DIM, 256), nn.SiLU(), nn.Linear(256, 128), nn.SiLU()
        )
        self.gru = nn.GRU(128, 128, batch_first=True)
        self.shared = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 128), nn.SiLU())
        self.action_head = nn.Linear(128, 23)
        self.torque_head = nn.Linear(128, 18)

    def forward(self, obs, hidden=None):
        features = self.encoder(((obs - self.obs_center) / self.obs_scale).clamp(-15.0, 15.0))
        history, hidden = self.gru(features, hidden)
        shared = self.shared(history)
        raw = torch.cat((self.action_head(shared), self.torque_head(shared)), dim=-1)
        return self.output_center + self.output_scale * raw, hidden

    def project(self, predicted):
        action = predicted[..., :23].clamp(self.action_low, self.action_high)
        torque = predicted[..., 23:].clamp(-self.torque_bound, self.torque_bound)
        return torch.cat((action, torque), dim=-1)

    def execute(self, predicted, spec):
        return compose_motor23(self.project(predicted), spec)
