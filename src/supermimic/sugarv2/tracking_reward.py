"""Reference tracking and measured task events for pure-PD SuperMimic."""

from dataclasses import dataclass

import torch

from supermimic.sugarv2.ball_teacher import BALL, BALL_VEL, CONTACT, QD, TCP, Q
from supermimic.sugarv2.dynamic_ppo_reward import RewardContext
from supermimic.sugarv2.dynamic_reference import (
    JOINTS,
    LOST,
    PLACE,
    REF_TCP,
    RELEASED,
    SETTLE,
    TCP_VEL,
    VELOCITIES,
)
from supermimic.sugarv2.dynamic_wheels import wheel_soft_contact


@dataclass(frozen=True)
class TrackingRewardConfig:
    base: tuple = (1.0, 0.35)
    orientation: tuple = (0.6, 0.045)
    leg: tuple = (0.40, 0.25, 0.20, 0.50)
    arm: tuple = (0.30, 0.25, 0.15, 0.50)
    jaw: tuple = (0.10, 0.008)
    tcp_coarse: tuple = (0.6, 0.30)
    tcp_fine: tuple = (0.6, 0.09)
    linear: tuple = (0.7, 0.30)
    wheels: tuple = (0.35, 3.0)
    leg_speed: tuple = (0.15, 1.5)
    arm_speed: tuple = (0.15, 1.2)
    angular: tuple = (0.10, 0.60)
    approach: tuple = (0.65, 0.30)
    slip: tuple = (0.5, 0.15)
    contact_height: float = 0.003
    contact_softness: float = 0.003
    grasp: float = 4.0
    placement: float = 15.0
    collision: float = -2.0
    fall: float = -7.0
    smooth: float = -0.25
    drop: float = -15.0


REWARD_CONFIG = TrackingRewardConfig()


def tracking_kernel(squared_error, weight_scale):
    weight, scale = weight_scale
    return weight * torch.exp(-squared_error / scale**2)


def joint_tracking(error, config):
    weight, scale, penalty, penalty_scale = config
    precise = weight * torch.exp(-(error / scale).square())
    robust = penalty * (torch.sqrt(1.0 + (error / penalty_scale).square()) - 1.0)
    return (precise - robust).mean(-1)


class ReferenceTrackingReward:
    def __init__(self, lane, config=REWARD_CONFIG):
        self.lane, self.bank = lane, lane.bank
        self.config = config
        self.cleared = torch.zeros(lane.count, dtype=torch.bool)
        self.touched_basket = torch.zeros_like(self.cleared)

    def reset(self, rows):
        self.cleared[rows] = False
        self.touched_basket[rows] = False

    def __call__(self, state, clip, frame, gate, motor, last, events, done, switch, *, stationary):
        lane = self.lane
        context = RewardContext(
            lane.gate,
            lane.assist_step[:, 1],
            lane.assist_step[:, 3],
            lane.robot_basket_contact,
            self.cleared,
            self.touched_basket,
        )
        reward, terms, cleared, touched = self.evaluate(
            state,
            clip,
            frame,
            gate,
            motor,
            last,
            events,
            done,
            switch,
            context,
            stationary=stationary,
        )
        self.cleared.copy_(cleared)
        self.touched_basket.copy_(touched)
        return reward, terms

    def evaluate(
        self, state, clip, frame, gate, motor, last, events, done, switch, context, *, stationary
    ):
        bank, cfg = self.bank, self.config
        ref = bank.at(clip, frame, stationary=stationary)
        position = (state[:, :3] - ref[:, :3]).square().sum(-1)
        orientation = 1 - (state[:, 3:7] * ref[:, 3:7]).sum(-1).square().clamp_max(1.0)
        q = state[:, Q] - ref[:, JOINTS]
        qd = state[:, QD] - ref[:, VELOCITIES]
        jaw = q[:, -2:].mean(-1).square()
        tcp = (state[:, TCP] - ref[:, REF_TCP.start : REF_TCP.start + 3]).square().sum(-1)
        linear = (state[:, 7:10] - ref[:, 7:10]).square().sum(-1)
        angular = (state[:, 10:13] - ref[:, 10:13]).square().mean(-1)
        gap = (state[:, BALL] - state[:, TCP]).square().sum(-1)
        fall, grasp, _, placed, _ = events
        _, clearance, lateral = bank.wheel_contact(state)
        soft_contact = wheel_soft_contact(clearance, cfg.contact_height, cfg.contact_softness)

        # Keep the original rim, grip and basket history for placement legality.
        ball = state[:, BALL]
        near = gap.sqrt() < 0.045
        slow = (state[:, BALL_VEL] - state[:, TCP_VEL]).norm(dim=-1) < 0.35
        grip = ((state[:, CONTACT] > 0.5).all(-1) | context.connected) & near & slow
        raised = ball[:, 2] - bank.scene[clip, bank.target(clip, gate), 2]
        over_opening = ((ball[:, :2] - bank.basket[:2]).abs() + bank.radius <= bank.half).all(-1)
        at_rim = (
            (gate[:, PLACE].bool() | grasp)
            & grip
            & (raised > 0.05)
            & over_opening
            & (ball[:, 2] - bank.radius > bank.rim)
        )
        cleared = context.cleared | at_rim
        touched = context.touched | context.collision
        released = gate[:, RELEASED].bool() | (~switch & context.gate[:, RELEASED].bool())
        legal = placed & released & (switch | (context.gate[:, SETTLE] > 0)) & cleared & ~touched
        drop = done & ~switch & ((context.gate[:, LOST] >= 3) | context.assist_drop)
        terms = {
            "base_position": tracking_kernel(position, cfg.base),
            "base_orientation": cfg.orientation[0] * torch.exp(-orientation / cfg.orientation[1]),
            "leg_position": joint_tracking(q[:, bank.legs], cfg.leg),
            "arm_position": joint_tracking(q[:, bank.arms], cfg.arm),
            "jaw_position": tracking_kernel(jaw, cfg.jaw),
            "tcp_coarse": tracking_kernel(tcp, cfg.tcp_coarse),
            "tcp_fine": tracking_kernel(tcp, cfg.tcp_fine),
            "linear_velocity": tracking_kernel(linear, cfg.linear),
            "wheel_speed": tracking_kernel(qd[:, bank.wheels].square().mean(-1), cfg.wheels),
            "leg_velocity": tracking_kernel(qd[:, bank.legs].square().mean(-1), cfg.leg_speed),
            "arm_velocity": tracking_kernel(qd[:, bank.arms].square().mean(-1), cfg.arm_speed),
            "angular_velocity": tracking_kernel(angular, cfg.angular),
            "approach": tracking_kernel(gap, cfg.approach) * ~gate[:, PLACE].bool(),
            "grasp": cfg.grasp * grasp,
            "placement": cfg.placement * legal,
            "slip": -cfg.slip[0] * (soft_contact * (lateral / cfg.slip[1]).square()).mean(-1),
            "collision": cfg.collision * context.collision,
            "fall": cfg.fall * fall,
            "smooth": cfg.smooth * (motor - last).square().mean(-1),
            "drop": cfg.drop * drop,
        }
        keep = ~(done | switch)
        return sum(terms.values()), terms, cleared & keep, touched & keep
